#!/usr/bin/env python3
"""Extract CLIDD keypoints and descriptors from an image using ONNX Runtime."""
import argparse
import os
import time

import cv2
import numpy as np
import onnxruntime as ort


def create_ort_session(onnx_path: str) -> ort.InferenceSession:
    avail = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
    return ort.InferenceSession(onnx_path, providers=providers)


def extract_clidd_onnx(img_rgb: np.ndarray,
                       session: ort.InferenceSession,
                       max_keypoints: int = 1024,
                       score_thresh: float = -5.0,
                       mask: np.ndarray = None):
    H, W = img_rgb.shape[:2]
    new_H = (H // 32) * 32
    new_W = (W // 32) * 32
    if new_H == 0 or new_W == 0 or max_keypoints <= 0:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 64), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    if H != new_H or W != new_W:
        resized_rgb = cv2.resize(img_rgb, (new_W, new_H), interpolation=cv2.INTER_LINEAR)
    else:
        resized_rgb = img_rgb
    resized_rgb = np.ascontiguousarray(resized_rgb, dtype=np.uint8)

    if mask is not None:
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        if mask.shape[0] != new_H or mask.shape[1] != new_W:
            mask_u8 = cv2.resize(mask, (new_W, new_H), interpolation=cv2.INTER_NEAREST)
        else:
            mask_u8 = mask.copy()
        mask_u8 = np.ascontiguousarray(mask_u8, dtype=np.uint8)
    else:
        mask_u8 = np.full((new_H, new_W), 255, dtype=np.uint8)

    mask_u8[:4, :] = 0
    mask_u8[-4:, :] = 0
    mask_u8[:, :4] = 0
    mask_u8[:, -4:] = 0

    max_cells = (new_H // 8) * (new_W // 8)
    k_val = min(int(max_keypoints), int(max_cells))
    if k_val <= 0:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 64), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    inputs = {
        "image": resized_rgb[np.newaxis, ...],
        "mask": mask_u8[np.newaxis, ...],
        "top_k": np.array([k_val], dtype=np.int64),
        "score_thresh": np.array([score_thresh], dtype=np.float32),
    }
    kpts, scores, descs = session.run(["keypoints", "scores", "descriptors"], inputs)
    kpts = kpts[0]
    scores = scores[0]
    descs = descs[0]

    valid = scores > score_thresh
    kpts = kpts[valid]
    scores = scores[valid]
    descs = descs[valid]

    if len(kpts) > 0 and (H != new_H or W != new_W):
        kpts = kpts.copy()
        kpts[:, 0] *= float(W) / float(new_W)
        kpts[:, 1] *= float(H) / float(new_H)

    return kpts, descs, scores


def main():
    parser = argparse.ArgumentParser(description="CLIDD ONNX Inference Test")
    parser.add_argument("image_path", type=str, help="Input image path")
    parser.add_argument("--onnx", type=str, default="model/clidd_l64_fp16.onnx", help="Path to CLIDD ONNX model")
    parser.add_argument("--mask", type=str, default=None, help="Optional grayscale mask image (non-zero = valid)")
    parser.add_argument("--max-keypoints", type=int, default=1024, help="Maximum number of keypoints")
    parser.add_argument("--score-thresh", type=float, default=-5.0, help="Score threshold")
    parser.add_argument("--output", type=str, default="onnx_output.jpg", help="Output visualization image path")
    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        raise FileNotFoundError(f"Image not found: {args.image_path}")
    if not os.path.exists(args.onnx):
        raise FileNotFoundError(f"ONNX model not found: {args.onnx}")

    img_bgr = cv2.imread(args.image_path)
    if img_bgr is None:
        raise RuntimeError(f"Failed to read image: {args.image_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    mask = None
    if args.mask is not None:
        mask = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Failed to read mask: {args.mask}")

    print(f"Loading ONNX model from {args.onnx}...")
    session = create_ort_session(args.onnx)
    print(f"Providers: {session.get_providers()}")

    t0 = time.perf_counter()
    keypoints, descriptors, scores = extract_clidd_onnx(
        img_rgb, session, max_keypoints=args.max_keypoints, score_thresh=args.score_thresh, mask=mask
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print("\n--- result ---")
    print(f" image: {img_bgr.shape[1]}x{img_bgr.shape[0]}")
    print(f" features: {len(keypoints)} (desc shape: {descriptors.shape})")
    print(f" inference time: {elapsed_ms:.2f} ms")

    out_img = img_bgr.copy()
    for pt in keypoints:
        x, y = int(round(pt[0])), int(round(pt[1]))
        cv2.circle(out_img, (x, y), 2, (0, 255, 0), -1)

    cv2.imwrite(args.output, out_img)
    print(f" saved: {args.output}")


if __name__ == "__main__":
    main()
