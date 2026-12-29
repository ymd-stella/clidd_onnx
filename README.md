# clidd_onnx

End-to-end ONNX models and FBoW vocabularies for [CLIDD](https://github.com/HITCSC/CLIDD) (`L64` / `S64`), designed for fast native C++ / Python inference via ONNX Runtime without Python/Triton runtime dependencies.

## Available Models

| Variant | File | Precision | Params | Size | Recommended Use | SHA-256 |
| :--- | :--- | :-: | :-: | :-: | :--- | :--- |
| **`L64`** (Default) | `model/clidd_l64_fp16.onnx` | FP16 backbone + FP32 head | 0.347M | 1.1 MB | **GPU (CUDA / TensorRT)**, best accuracy & robustness | `6d7a590f85d71ccd0bfe3778d10124dd4ff4bb2a6d9914997375a9d3baaf69f4` |
| **`S64`** (Lightweight) | `model/clidd_s64_fp32.onnx` | FP32 | 0.100M | 414 KB | **CPU / low-power edge devices** (~1.6-1.8x faster than `L64` on CPU) | `fb44bae432dbdb786e6bbcc5137a8cdd8c19ecd4f13e27a62cd68de6ed4a22f3` |

### Model I/O Specification (opset 17, single self-contained ONNX)

Each model integrates the backbone, 5x5 NMS, mask filtering, 8x8 cell max-reduction, dynamic Top-K selection, and standard ONNX `GridSample` + `MatMul` + `L2Normalize` descriptor sampling in a single graph:

- **Inputs**:
  - `image`: `uint8 [1, H, W, 3]` (RGB; `H` and `W` must be multiples of 32)
  - `mask`: `uint8 [1, H, W]` (non-zero = valid, 0 = masked out)
  - `top_k`: `int64 [1]` (maximum number of keypoints, `<= (H / 8) * (W / 8)`)
  - `score_thresh`: `float32 [1]` (minimum keypoint score; unnormalized real value that can be negative, higher = stricter, upstream CLIDD default `-5.0`)
- **Outputs**:
  - `keypoints`: `float32 [1, K, 2]` (`(x, y)` coordinates in resized image space)
  - `scores`: `float32 [1, K]` (sorted descending; padded entries have score `-1e4`)
  - `descriptors`: `float32 [1, K, 64]` (L2-normalized 64-D float descriptors)

## Usage

Install minimal runtime dependencies (no PyTorch or Triton required for inference):

```shell
pip install onnxruntime-gpu opencv-python numpy
# or onnxruntime for CPU inference
```

Extract keypoints from a single image:

```shell
python3 script/clidd_onnx_extract.py image.jpg
# Lightweight S64 (CPU-friendly):
python3 script/clidd_onnx_extract.py image.jpg --onnx model/clidd_s64_fp32.onnx
```

Match keypoints between two images:

```shell
python3 script/clidd_onnx_matching.py image1.jpg image2.jpg
```

Dump features for FBoW vocabulary creation:

```shell
python3 script/fbow_dump_features.py clidd features.bin /path/to/images_dir
```

Re-export ONNX from upstream `HITCSC/CLIDD` weights (requires PyTorch and `onnx`):

```shell
python3 script/export_clidd_onnx.py --clidd-dir /path/to/CLIDD --model L64 --output model/clidd_l64_fp16.onnx
python3 script/export_clidd_onnx.py --clidd-dir /path/to/CLIDD --model S64 --fp32 --output model/clidd_s64_fp32.onnx
```

## Pre-built FBoW Vocabularies

Pre-built FBoW vocabularies (`k=10, L=6`) generated exclusively from EuRoC MAV dataset images are available in GitHub Releases (`v1.0.0`). Use the vocabulary matching your chosen model variant:

| Variant | Vocabulary File | Size | SHA-256 | Download |
| :--- | :--- | :-: | :--- | :--- |
| **`L64`** | `clidd_l64.fbow` | 253 MB | `6cb83d47649ec5d471f3c5fb373e8be0af595376a8b9aa02c646585ae9a941e3` | [v1.0.0/clidd_l64.fbow](https://github.com/ymd-stella/clidd_onnx/releases/download/v1.0.0/clidd_l64.fbow) |
| **`S64`** | `clidd_s64.fbow` | 253 MB | `f38a20c513290ac1f54ac1f4251f1a8a22135f125fde28dee39e8c0fb6d320fa` | [v1.0.0/clidd_s64.fbow](https://github.com/ymd-stella/clidd_onnx/releases/download/v1.0.0/clidd_s64.fbow) |

## License

This project is licensed under the [MIT License](LICENSE).

### Acknowledgement & Dataset Notice

- The ONNX models provided in this repository are converted from the original PyTorch architecture and pretrained weights (`L64.pth` / `S64.pth`, release `v1.0`) of [HITCSC/CLIDD](https://github.com/HITCSC/CLIDD), which is licensed under the MIT License (`Copyright (c) 2024 HITCSC-Robotics`).
- **Training Data Notice (Upstream Pretrained Weights):** According to the CLIDD paper ([arXiv:2601.09230](https://arxiv.org/abs/2601.09230), Section 4.3), the upstream pretrained weights were trained with MegaDepth (CC BY 4.0) alongside sampled subsets of ScanNet (non-commercial research and educational Terms of Use) and Revisitop1m (YFCC100M / Flickr Creative Commons), using ALIKED-N32 (BSD-3-Clause) as teacher. Depending on your intended use (especially commercial deployment), please review the upstream dataset terms of use in addition to the MIT License.
- **FBoW Vocabulary Attribution:** `clidd_l64.fbow` and `clidd_s64.fbow` were built with [stella-cv/FBoW](https://github.com/stella-cv/FBoW) (MIT License) using images from the [EuRoC MAV Dataset](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets) (M. Burri et al., *"The EuRoC Micro Aerial Vehicle Datasets"*, IJRR 2016), licensed under **CC BY 4.0**.

## References

- [HITCSC/CLIDD](https://github.com/HITCSC/CLIDD)
- [CLIDD Paper (arXiv:2601.09230)](https://arxiv.org/abs/2601.09230)
- [stella-cv/FBoW](https://github.com/stella-cv/FBoW)
- [stella-cv/stella_vslam](https://github.com/stella-cv/stella_vslam)
