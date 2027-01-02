#!/usr/bin/env python3
"""Dump feature descriptors from image directories or an image list in FBoW binary format."""
import argparse
import glob
import os
import struct
import time

import cv2
import numpy as np

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def get_cv_type(arr: np.ndarray) -> int:
    if arr.dtype == np.uint8:
        return 0  # CV_8UC1
    if arr.dtype == np.float32:
        return 5  # CV_32FC1
    raise ValueError(f"Unsupported dtype: {arr.dtype}. Expected uint8 or float32.")


def write_feature_mat(f, mat):
    if mat is None or len(mat) == 0:
        f.write(struct.pack("<I", 0))  # cols
        f.write(struct.pack("<I", 0))  # rows
        f.write(struct.pack("<I", 5))  # type (CV_32FC1)
        return 0

    mat = np.ascontiguousarray(mat)
    rows, cols = mat.shape
    cv_type = get_cv_type(mat)
    f.write(struct.pack("<I", cols))
    f.write(struct.pack("<I", rows))
    f.write(struct.pack("<I", cv_type))
    f.write(mat.tobytes())
    return rows


def save_features_to_file(filename: str, features: list, desc_name: str, rewrite: bool = True):
    if not rewrite and os.path.exists(filename):
        raise RuntimeError(f"Output file {filename} already exists")

    with open(filename, "wb") as f:
        desc_bytes = desc_name.encode("utf-8")[:19]
        f.write(struct.pack("20s", desc_bytes))
        f.write(struct.pack("<I", len(features)))
        for mat in features:
            write_feature_mat(f, mat)


def select_evenly(items: list, k: int) -> list:
    n = len(items)
    if k <= 0 or n <= k:
        return list(items)
    if k == 1:
        return [items[0]]
    return [items[int(round(i * (n - 1) / (k - 1)))] for i in range(k)]


def collect_images_from_dir(images_dir: str, recursive: bool, max_images: int) -> list:
    paths = []
    if recursive:
        for root, _, files in os.walk(images_dir):
            for name in files:
                if name.lower().endswith(IMAGE_EXTS):
                    paths.append(os.path.join(root, name))
    else:
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            paths.extend(glob.glob(os.path.join(images_dir, ext)))
            paths.extend(glob.glob(os.path.join(images_dir, ext.upper())))

    paths = sorted(set(paths))
    if max_images > 0:
        paths = select_evenly(paths, max_images)
    return paths


def collect_images_from_list(list_path: str) -> list:
    base_dir = os.path.dirname(os.path.abspath(list_path))
    paths = []
    with open(list_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if os.path.exists(line):
                paths.append(line)
            else:
                paths.append(os.path.join(base_dir, line))
    return paths


def maybe_resize(img: np.ndarray, max_side: int) -> np.ndarray:
    if max_side <= 0:
        return img
    h, w = img.shape[:2]
    cur_max = max(h, w)
    if cur_max <= max_side:
        return img
    scale = float(max_side) / float(cur_max)
    return cv2.resize(
        img,
        (int(round(w * scale)), int(round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


def dump_features_streaming(
    output_path: str,
    image_paths: list,
    descriptor: str,
    onnx_path: str = None,
    max_keypoints: int = 2048,
    score_thresh: float = -5.0,
    max_side: int = 0,
    log_interval: int = 500,
    rewrite: bool = True,
):
    if not rewrite and os.path.exists(output_path):
        raise RuntimeError(f"Output file {output_path} already exists")

    session = None
    feat_detector = None
    extract_clidd_onnx_fn = None
    if descriptor == "orb":
        feat_detector = cv2.ORB_create(2000)
    elif descriptor == "brisk":
        feat_detector = cv2.BRISK_create()
    elif descriptor == "akaze":
        feat_detector = cv2.AKAZE_create(
            descriptor_type=cv2.AKAZE_DESCRIPTOR_MLDB,
            descriptor_size=0,
            descriptor_channels=3,
            threshold=1e-4,
        )
    elif descriptor == "clidd":
        if not onnx_path or not os.path.exists(onnx_path):
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
        from clidd_onnx_extract import create_ort_session, extract_clidd_onnx

        print(f"Loading CLIDD ONNX model from {onnx_path}...")
        session = create_ort_session(onnx_path)
        extract_clidd_onnx_fn = extract_clidd_onnx
    else:
        raise ValueError(f"Invalid descriptor: {descriptor}")

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print(f"Extracting {descriptor} features from {len(image_paths)} images -> {output_path} ...")
    t0 = time.monotonic()
    num_written = 0
    num_skipped = 0
    total_descs = 0
    log_every = max(1, log_interval)

    with open(output_path, "wb") as f:
        desc_bytes = descriptor.encode("utf-8")[:19]
        f.write(struct.pack("20s", desc_bytes))
        f.write(struct.pack("<I", 0))  # placeholder for image count

        for idx, path in enumerate(image_paths, 1):
            if descriptor == "clidd":
                img = cv2.imread(path)
                if img is None:
                    print(f"Could not open image: {path}", flush=True)
                    num_skipped += 1
                    continue
                img = maybe_resize(img, max_side)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                keypoints, descriptors, _ = extract_clidd_onnx_fn(
                    img_rgb, session, max_keypoints=max_keypoints, score_thresh=score_thresh
                )
            else:
                image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if image is None:
                    print(f"Could not open image: {path}", flush=True)
                    num_skipped += 1
                    continue
                image = maybe_resize(image, max_side)
                keypoints, descriptors = feat_detector.detectAndCompute(image, None)

            num_kpts = len(keypoints) if keypoints is not None else 0
            total_descs += write_feature_mat(f, descriptors)
            num_written += 1

            if log_every == 1:
                print(f"{path}: {num_kpts} features", flush=True)
            elif idx % log_every == 0 or idx == len(image_paths):
                elapsed = time.monotonic() - t0
                rate = num_written / max(1e-6, elapsed)
                print(
                    f"[{idx}/{len(image_paths)}] written={num_written} skipped={num_skipped} "
                    f"total_descs={total_descs} ({rate:.1f} img/s, elapsed={elapsed:.1f}s)",
                    flush=True,
                )

        # Patch image count at byte offset 20
        f.seek(20)
        f.write(struct.pack("<I", num_written))

    elapsed = time.monotonic() - t0
    print(
        f"Done: written={num_written}/{len(image_paths)} skipped={num_skipped} "
        f"total_descs={total_descs} elapsed={elapsed:.1f}s"
    )


def main():
    parser = argparse.ArgumentParser(description="Create FBoW feature dump from images")
    parser.add_argument("descriptor", type=str, help="clidd, orb, brisk, or akaze")
    parser.add_argument("output", type=str, help="Output binary file (e.g., features.bin)")
    parser.add_argument("images_dirs", nargs="*", help="One or more directories containing images")
    parser.add_argument(
        "--image-list",
        type=str,
        default=None,
        help="Text file with one image path per line (relative paths resolved against the list file directory)",
    )
    parser.add_argument("--recursive", action="store_true", help="Recursively search image directories")
    parser.add_argument(
        "--max-images-per-dir",
        type=int,
        default=0,
        help="Evenly subsample at most N images per input directory (0 = no cap)",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=0,
        help="Resize images whose longer side exceeds N pixels (0 = no resize)",
    )
    parser.add_argument("--onnx", type=str, default="model/clidd_l64_fp16.onnx", help="Path to CLIDD ONNX model")
    parser.add_argument("--max-keypoints", type=int, default=2048, help="Max keypoints per image for CLIDD")
    parser.add_argument("--score-thresh", type=float, default=-5.0, help="Score threshold for CLIDD")
    parser.add_argument("--stride", type=int, default=1, help="Subsample every N-th image")
    parser.add_argument(
        "--log-interval",
        type=int,
        default=500,
        help="Print progress every N images (use 1 to print each image)",
    )
    args = parser.parse_args()

    if not args.images_dirs and not args.image_list:
        parser.error("Specify at least one images directory or --image-list.")

    image_paths = []
    if args.image_list:
        image_paths.extend(collect_images_from_list(args.image_list))
    for images_dir in args.images_dirs:
        image_paths.extend(
            collect_images_from_dir(images_dir, recursive=args.recursive, max_images=args.max_images_per_dir)
        )

    # Preserve order while deduplicating
    seen = set()
    unique_paths = []
    for p in image_paths:
        if p not in seen:
            seen.add(p)
            unique_paths.append(p)

    image_paths = unique_paths[:: max(1, args.stride)]
    if not image_paths:
        raise RuntimeError("No images found for the given inputs")

    dump_features_streaming(
        args.output,
        image_paths,
        args.descriptor,
        onnx_path=args.onnx,
        max_keypoints=args.max_keypoints,
        score_thresh=args.score_thresh,
        max_side=args.max_side,
        log_interval=args.log_interval,
    )
    print("Success!")


if __name__ == "__main__":
    main()
