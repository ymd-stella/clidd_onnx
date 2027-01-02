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

Pre-built FBoW vocabularies (`k=10, L=6`) are available in GitHub Releases. Use the vocabulary matching your chosen model variant:

### `v1.1.0` (Recommended)

Built with **IDF leaf weights** (`log(N / df)`) and **L2-normalized float cluster centers** (`--normalize-float`) on 18,000 curated **CC BY 4.0** images (73.1% outdoor / 26.9% indoor):

| Variant | Vocabulary File | Size | Descriptors | Leaf Fill | IDF Weights | SHA-256 | Download |
| :--- | :--- | :-: | :-: | :-: | :-: | :--- | :--- |
| **`L64`** | `clidd_l64.fbow` | 284 MB | 22.8M | 99.45% | `0.00..9.80` | `694977e6462309fac075a7251805877b95542d8912dd8dcdb87316c87acbfd6c` | [v1.1.0/clidd_l64.fbow](https://github.com/ymd-stella/clidd_onnx/releases/download/v1.1.0/clidd_l64.fbow) |
| **`S64`** | `clidd_s64.fbow` | 283 MB | 22.5M | 99.16% | `0.00..9.80` | `e26aca53919efdb129b4a1111b8a327d7b5bd90cd17cb0382b6e264c4e995a39` | [v1.1.0/clidd_s64.fbow](https://github.com/ymd-stella/clidd_onnx/releases/download/v1.1.0/clidd_s64.fbow) |

### `v1.0.0` (Legacy, EuRoC MAV only)

Generated exclusively from EuRoC MAV indoor grayscale images without IDF leaf weights (all leaf weights `1.0`).

| Variant | Vocabulary File | Size | SHA-256 | Download |
| :--- | :--- | :-: | :--- | :--- |
| **`L64`** | `clidd_l64.fbow` | 253 MB | `6cb83d47649ec5d471f3c5fb373e8be0af595376a8b9aa02c646585ae9a941e3` | [v1.0.0/clidd_l64.fbow](https://github.com/ymd-stella/clidd_onnx/releases/download/v1.0.0/clidd_l64.fbow) |
| **`S64`** | `clidd_s64.fbow` | 253 MB | `f38a20c513290ac1f54ac1f4251f1a8a22135f125fde28dee39e8c0fb6d320fa` | [v1.0.0/clidd_s64.fbow](https://github.com/ymd-stella/clidd_onnx/releases/download/v1.0.0/clidd_s64.fbow) |

### Reproducing FBoW Vocabularies (`v1.1.0`)

Requires [stella-cv/FBoW](https://github.com/stella-cv/FBoW) built with IDF leaf weights and `--normalize-float` support (merged in `master`).

```shell
# 1. Download and curate the 18,000 CC BY 4.0 images (~8.6 GB on disk)
python3 script/prepare_fbow_dataset.py --output-dir ./fbow_v1_1_data

# 2. Extract CLIDD L64 descriptors (streaming binary dump, ~5.5 GB)
python3 script/fbow_dump_features.py clidd ./fbow_v1_1_data/clidd_l64_features.bin \
    --image-list ./fbow_v1_1_data/image_list.txt \
    --onnx model/clidd_l64_fp16.onnx

# 3. Create the vocabulary with IDF leaf weights (enabled by default) and float center L2 normalization
fbow_create_vocabulary ./fbow_v1_1_data/clidd_l64_features.bin ./fbow_v1_1_data/clidd_l64.fbow \
    -k 10 -l 6 -t 12 --max-iters 10 --normalize-float -v

# For S64, repeat steps 2-3 with --onnx model/clidd_s64_fp32.onnx:
python3 script/fbow_dump_features.py clidd ./fbow_v1_1_data/clidd_s64_features.bin \
    --image-list ./fbow_v1_1_data/image_list.txt \
    --onnx model/clidd_s64_fp32.onnx
fbow_create_vocabulary ./fbow_v1_1_data/clidd_s64_features.bin ./fbow_v1_1_data/clidd_s64.fbow \
    -k 10 -l 6 -t 12 --max-iters 10 --normalize-float -v
```

## License

This project is licensed under the [MIT License](LICENSE).

### Acknowledgement & Dataset Notice

- The ONNX models provided in this repository are converted from the original PyTorch architecture and pretrained weights (`L64.pth` / `S64.pth`, release `v1.0`) of [HITCSC/CLIDD](https://github.com/HITCSC/CLIDD), which is licensed under the MIT License (`Copyright (c) 2024 HITCSC-Robotics`).
- **Training Data Notice (Upstream Pretrained Weights):** According to the CLIDD paper ([arXiv:2601.09230](https://arxiv.org/abs/2601.09230), Section 4.3), the upstream pretrained weights were trained with MegaDepth (CC BY 4.0) alongside sampled subsets of ScanNet (non-commercial research and educational Terms of Use) and Revisitop1m (YFCC100M / Flickr Creative Commons), using ALIKED-N32 (BSD-3-Clause) as teacher. Depending on your intended use (especially commercial deployment), please review the upstream dataset terms of use in addition to the MIT License.
- **FBoW Vocabulary Attribution (`v1.1.0`):** `v1.1.0/clidd_l64.fbow` and `v1.1.0/clidd_s64.fbow` were built with [stella-cv/FBoW](https://github.com/stella-cv/FBoW) (MIT License) exclusively from the following **CC BY 4.0** datasets (18,000 images total, 73.1% outdoor):
  - **Boreas** (8,000 images, 4 seasons): K. Burnett et al., *"Boreas: A Multi-Season Autonomous Driving Dataset"*, IJRR 2023 ([boreas.utias.utoronto.ca](https://www.boreas.utias.utoronto.ca/), **CC BY 4.0**).
  - **TartanAir** (6,000 images: 4,400 outdoor + 1,600 indoor): W. Wang et al., *"TartanAir: A Dataset to Push the Limits of Visual SLAM"*, IROS 2020 ([theairlab.org/tartanair-dataset](https://theairlab.org/tartanair-dataset/), **CC BY 4.0**).
  - **TUM-VI** (4,000 images: `corridor1`, `room1`, `slides1`): D. Schubert et al., *"The TUM VI Benchmark for Evaluating Visual-Inertial Odometry"*, IROS 2018 ([cvg.cit.tum.de/data/datasets/visual-inertial-dataset](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset), **CC BY 4.0**).
- **FBoW Vocabulary Attribution (`v1.0.0` legacy):** `v1.0.0/clidd_l64.fbow` and `v1.0.0/clidd_s64.fbow` were built with [stella-cv/FBoW](https://github.com/stella-cv/FBoW) (MIT License) using images from the [EuRoC MAV Dataset](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets) (M. Burri et al., *"The EuRoC Micro Aerial Vehicle Datasets"*, IJRR 2016, **CC BY 4.0**).

## References

- [HITCSC/CLIDD](https://github.com/HITCSC/CLIDD)
- [CLIDD Paper (arXiv:2601.09230)](https://arxiv.org/abs/2601.09230)
- [stella-cv/FBoW](https://github.com/stella-cv/FBoW)
- [stella-cv/stella_vslam](https://github.com/stella-cv/stella_vslam)
