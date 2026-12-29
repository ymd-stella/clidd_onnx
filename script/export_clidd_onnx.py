#!/usr/bin/env python3
"""Export HITCSC/CLIDD pretrained weights to a single end-to-end ONNX model.

Replaces the Triton deformable_sample_project kernel with standard ONNX
GridSample + MatMul + L2Normalize and adds GPU-side 5x5 NMS, mask filtering,
8x8 cell max-reduction, and dynamic Top-K selection.
"""
import argparse
import copy
import os
import sys
import types

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F


def _ensure_triton_stub():
    """Allow importing HITCSC/CLIDD without Triton installed."""
    try:
        import triton  # noqa: F401
        return
    except ImportError:
        pass

    stub = types.ModuleType("model.triton_plugin")

    def _unsupported(*args, **kwargs):
        raise RuntimeError("Triton kernel is not used during ONNX export.")

    stub.deformable_sample_project = _unsupported
    sys.modules["model.triton_plugin"] = stub


class CLIDDEndToEndONNX(nn.Module):
    def __init__(self, clidd_model: nn.Module, use_fp16_backbone: bool = True,
                 cell_size: int = 8, radius: int = 2):
        super().__init__()
        self.model = copy.deepcopy(clidd_model).eval()
        self.use_fp16_backbone = use_fp16_backbone
        self.cell_size = cell_size
        self.radius = radius
        self.mp = nn.MaxPool2d(radius * 2 + 1, 1, radius)

        c0 = self.model.block1[0].layer[0].out_channels
        c1 = self.model.block2[1].layer[0].out_channels
        c2 = self.model.block3[1].layer[0].out_channels
        self.c_splits = (c0, c1, c2)
        self.M = self.model.post_conv.weight.shape[3]
        self.cdesc = self.model.post_conv.weight.shape[0]
        self.max_offset = float(self.model.max_offset)

        wo1, wo2, wo3 = self.model.dcn.weight.detach().split([c0, c1, c2], dim=1)
        self.register_buffer("wo1_t", wo1.squeeze(-1).squeeze(-1).t().contiguous())
        self.register_buffer("wo2_t", wo2.squeeze(-1).squeeze(-1).t().contiguous())
        self.register_buffer("wo3_t", wo3.squeeze(-1).squeeze(-1).t().contiguous())
        self.register_buffer("bo", self.model.dcn.bias.detach().contiguous())

        wp1, wp2, wp3 = self.model.post_conv.weight.detach().split([c0, c1, c2], dim=1)
        self.register_buffer("wp1_t", wp1.squeeze(2).reshape(self.cdesc, c0 * self.M).t().contiguous())
        self.register_buffer("wp2_t", wp2.squeeze(2).reshape(self.cdesc, c1 * self.M).t().contiguous())
        self.register_buffer("wp3_t", wp3.squeeze(2).reshape(self.cdesc, c2 * self.M).t().contiguous())
        self.register_buffer("bp", self.model.post_conv.bias.detach().contiguous())

        if use_fp16_backbone:
            self.model.half()

    def _sample_std(self, d0, d1, d2, kpts_norm, W_f, H_f):
        s0 = F.grid_sample(d0, kpts_norm, mode="bilinear", padding_mode="zeros", align_corners=False)
        s1 = F.grid_sample(d1, kpts_norm, mode="bilinear", padding_mode="zeros", align_corners=False)
        s2 = F.grid_sample(d2, kpts_norm, mode="bilinear", padding_mode="zeros", align_corners=False)
        s0 = s0.squeeze(-1).transpose(1, 2)
        s1 = s1.squeeze(-1).transpose(1, 2)
        s2 = s2.squeeze(-1).transpose(1, 2)

        offset = (
            torch.matmul(s0, self.wo1_t)
            + torch.matmul(s1, self.wo2_t)
            + torch.matmul(s2, self.wo3_t)
            + self.bo
        )
        offset = offset.reshape(1, -1, 3 * self.M, 2).clamp(-self.max_offset, self.max_offset)
        wh = torch.stack([W_f, H_f]).reshape(1, 1, 1, 2)
        offset = offset / wh * 2.0
        off0, off1, off2 = torch.split(offset, self.M, dim=2)

        f0 = F.grid_sample(d0, kpts_norm + off0, mode="bilinear", padding_mode="zeros", align_corners=False)
        f1 = F.grid_sample(d1, kpts_norm + off1, mode="bilinear", padding_mode="zeros", align_corners=False)
        f2 = F.grid_sample(d2, kpts_norm + off2, mode="bilinear", padding_mode="zeros", align_corners=False)
        f0 = f0.permute(0, 2, 1, 3).reshape(1, -1, self.c_splits[0] * self.M)
        f1 = f1.permute(0, 2, 1, 3).reshape(1, -1, self.c_splits[1] * self.M)
        f2 = f2.permute(0, 2, 1, 3).reshape(1, -1, self.c_splits[2] * self.M)

        desc = (
            torch.matmul(f0, self.wp1_t)
            + torch.matmul(f1, self.wp2_t)
            + torch.matmul(f2, self.wp3_t)
            + self.bp
        )
        return F.normalize(desc, p=2, dim=-1)

    def forward(self, image_u8: torch.Tensor, mask_u8: torch.Tensor,
                top_k: torch.Tensor, score_thresh: torch.Tensor):
        dtype_bb = torch.float16 if self.use_fp16_backbone else torch.float32
        x = image_u8.to(dtype_bb).permute(0, 3, 1, 2) * (1.0 / 255.0)
        shape_hw = torch.ops.aten._shape_as_tensor(x).to(x.device)
        H_i64 = shape_hw[2].to(torch.int64)
        W_i64 = shape_hw[3].to(torch.int64)
        H_f = shape_hw[2].to(torch.float32)
        W_f = shape_hw[3].to(torch.float32)

        (d0, d1, d2), raw_detect = self.model(x)
        raw_detect = raw_detect.to(torch.float32)
        d0 = d0.to(torch.float32)
        d1 = d1.to(torch.float32)
        d2 = d2.to(torch.float32)

        is_max = raw_detect == self.mp(raw_detect)
        mask_ok = (mask_u8 > 0).unsqueeze(1)
        thr = score_thresh.reshape(1, 1, 1, 1)
        valid = is_max & mask_ok & (raw_detect > thr)

        neg_val = torch.tensor(-1e4, dtype=torch.float32, device=x.device)
        masked_score = torch.where(valid, raw_detect, neg_val)

        cs = self.cell_size
        Hc = torch.div(H_i64, cs, rounding_mode="floor")
        Wc = torch.div(W_i64, cs, rounding_mode="floor")
        cells = masked_score.reshape(1, Hc, cs, Wc, cs).permute(0, 1, 3, 2, 4).reshape(1, Hc * Wc, cs * cs)
        cell_scores, local_idx = torch.max(cells, dim=2)

        k_scalar = top_k[0]
        scores, cell_top_idx = torch.topk(cell_scores, k=k_scalar, dim=1, largest=True, sorted=True)
        chosen_local = torch.gather(local_idx, 1, cell_top_idx)

        cy = torch.div(cell_top_idx, Wc, rounding_mode="floor")
        cx = torch.remainder(cell_top_idx, Wc)
        ly = torch.div(chosen_local, cs, rounding_mode="floor")
        lx = torch.remainder(chosen_local, cs)

        ys = (cy * cs + ly).to(torch.float32)
        xs = (cx * cs + lx).to(torch.float32)
        kpts = torch.stack([xs, ys], dim=-1)

        wh = torch.stack([W_f, H_f]).reshape(1, 1, 1, 2)
        kpts_norm = (kpts.unsqueeze(2) + 0.5) / wh * 2.0 - 1.0
        descs = self._sample_std(d0, d1, d2, kpts_norm, W_f, H_f)
        return kpts, scores, descs


def main():
    parser = argparse.ArgumentParser(description="Export HITCSC/CLIDD to end-to-end ONNX")
    parser.add_argument("--clidd-dir", type=str, required=True, help="Path to cloned HITCSC/CLIDD repository")
    parser.add_argument("--model", type=str, default="L64", help="CLIDD model variant (e.g., S64, M64, L64)")
    parser.add_argument("--weights", type=str, default=None, help="Path to .pth weights (defaults to <clidd-dir>/weights/<model>.pth)")
    parser.add_argument("--output", type=str, default="model/clidd_l64_fp16.onnx", help="Output ONNX file path")
    parser.add_argument("--fp32", action="store_true", help="Export full FP32 backbone instead of FP16")
    parser.add_argument("--cell-size", type=int, default=8, help="Spatial reduction cell size (must divide 32)")
    parser.add_argument("--radius", type=int, default=2, help="NMS radius (default: 2 for 5x5 NMS)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    clidd_dir = os.path.abspath(args.clidd_dir)
    if not os.path.isdir(clidd_dir):
        raise FileNotFoundError(f"CLIDD directory not found: {clidd_dir}")

    weights_path = args.weights or os.path.join(clidd_dir, "weights", f"{args.model}.pth")
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    sys.path.insert(0, clidd_dir)
    _ensure_triton_stub()
    from clidd import CLIDD
    from model.model import Model

    if args.model not in CLIDD.cfgs:
        raise ValueError(f"Unknown CLIDD variant '{args.model}'. Choices: {list(CLIDD.cfgs.keys())}")

    device_str = args.device
    if device_str == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.fp32 and device_str == "cpu":
        raise RuntimeError("FP16 backbone export requires CUDA; pass --fp32 for CPU export.")
    device = torch.device(device_str)

    base_model = Model(**CLIDD.cfgs[args.model])
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    base_model.load_state_dict(state_dict)
    base_model.eval()

    e2e = CLIDDEndToEndONNX(
        base_model,
        use_fp16_backbone=(not args.fp32),
        cell_size=args.cell_size,
        radius=args.radius,
    ).eval().to(device)

    dummy_h, dummy_w = 480, 640
    img_u8 = torch.randint(0, 256, (1, dummy_h, dummy_w, 3), dtype=torch.uint8, device=device)
    mask_u8 = torch.full((1, dummy_h, dummy_w), 255, dtype=torch.uint8, device=device)
    mask_u8[:, :4, :] = 0
    mask_u8[:, -4:, :] = 0
    mask_u8[:, :, :4] = 0
    mask_u8[:, :, -4:] = 0
    top_k = torch.tensor([1024], dtype=torch.int64, device=device)
    score_thr = torch.tensor([-5.0], dtype=torch.float32, device=device)

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with torch.inference_mode():
        export_kwargs = dict(
            input_names=["image", "mask", "top_k", "score_thresh"],
            output_names=["keypoints", "scores", "descriptors"],
            dynamic_axes={
                "image": {1: "height", 2: "width"},
                "mask": {1: "height", 2: "width"},
                "keypoints": {1: "num_kpts"},
                "scores": {1: "num_kpts"},
                "descriptors": {1: "num_kpts"},
            },
            opset_version=17,
            do_constant_folding=True,
        )
        # Prefer legacy TorchScript exporter on PyTorch >= 2.6 where dynamo=True may be default
        if "dynamo" in torch.onnx.export.__code__.co_varnames:
            export_kwargs["dynamo"] = False

        torch.onnx.export(e2e, (img_u8, mask_u8, top_k, score_thr), args.output, **export_kwargs)

    model_proto = onnx.load(args.output)
    onnx.checker.check_model(model_proto)
    size_kb = os.path.getsize(args.output) / 1024.0
    print(f"Exported and verified ONNX model ({size_kb:.1f} KB): {args.output}")


if __name__ == "__main__":
    main()
