#!/usr/bin/env python3
"""Dump feature descriptors from an image directory in FBoW binary format."""
import argparse
import glob
import os
import struct

import cv2
import numpy as np

from clidd_onnx_extract import create_ort_session, extract_clidd_onnx


def get_cv_type(arr: np.ndarray) -> int:
    if arr.dtype == np.uint8:
        return 0  # CV_8UC1
    if arr.dtype == np.float32:
        return 5  # CV_32FC1
    raise ValueError(f"Unsupported dtype: {arr.dtype}. Expected uint8 or float32.")


def save_features_to_file(filename: str, features: list, desc_name: str, rewrite: bool = True):
    if not rewrite and os.path.exists(filename):
        raise RuntimeError(f"Output file {filename} already exists")

    with open(filename, "wb") as f:
        desc_bytes = desc_name.encode("utf-8")[:19]
        f.write(struct.pack("20s", desc_bytes))
        f.write(struct.pack("<I", len(features)))

        for mat in features:
            if mat is None or len(mat) == 0:
                f.write(struct.pack("<I", 0))  # cols
                f.write(struct.pack("<I", 0))  # rows
                f.write(struct.pack("<I", 5))  # type (CV_32FC1)
                continue

            mat = np.ascontiguousarray(mat)
            rows, cols = mat.shape
            cv_type = get_cv_type(mat)

            f.write(struct.pack("<I", cols))
            f.write(struct.pack("<I", rows))
            f.write(struct.pack("<I", cv_type))
            f.write(mat.tobytes())


def load_features(image_paths: list, descriptor: str, onnx_path: str = None,
                  max_keypoints: int = 2048, score_thresh: float = -5.0) -> list:
    print("Extracting features ...")

    session = None
    feat_detector = None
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
        print(f"Loading CLIDD ONNX model from {onnx_path}...")
        session = create_ort_session(onnx_path)
    else:
        raise ValueError(f"Invalid descriptor: {descriptor}")

    features = []
    for path in image_paths:
        if descriptor == "clidd":
            img = cv2.imread(path)
            if img is None:
                print(f"Could not open image: {path}")
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            keypoints, descriptors, _ = extract_clidd_onnx(
                img_rgb, session, max_keypoints=max_keypoints, score_thresh=score_thresh
            )
        else:
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                print(f"Could not open image: {path}")
                continue
            keypoints, descriptors = feat_detector.detectAndCompute(image, None)

        num_kpts = len(keypoints) if keypoints is not None else 0
        print(f"{path}: {num_kpts} features")
        features.append(descriptors)

    print(f"Done extracting features from {len(features)} images")
    return features


def main():
    parser = argparse.ArgumentParser(description="Create FBoW feature dump from images")
    parser.add_argument("descriptor", type=str, help="clidd, orb, brisk, or akaze")
    parser.add_argument("output", type=str, help="Output binary file (e.g., features.bin)")
    parser.add_argument("images_dir", type=str, help="Directory containing images")
    parser.add_argument("--onnx", type=str, default="model/clidd_l64_fp16.onnx", help="Path to CLIDD ONNX model")
    parser.add_argument("--max-keypoints", type=int, default=2048, help="Max keypoints per image for CLIDD")
    parser.add_argument("--score-thresh", type=float, default=-5.0, help="Score threshold for CLIDD")
    parser.add_argument("--stride", type=int, default=1, help="Subsample every N-th image")
    args = parser.parse_args()

    image_paths = []
    for ext in ["*.jpg", "*.jpeg", "*.png"]:
        image_paths.extend(glob.glob(os.path.join(args.images_dir, ext)))
        image_paths.extend(glob.glob(os.path.join(args.images_dir, ext.upper())))

    image_paths = sorted(set(image_paths))[:: max(1, args.stride)]
    if not image_paths:
        raise RuntimeError(f"No images found in {args.images_dir}")

    features = load_features(
        image_paths,
        args.descriptor,
        onnx_path=args.onnx,
        max_keypoints=args.max_keypoints,
        score_thresh=args.score_thresh,
    )

    print(f"Saving features to {args.output} ...")
    save_features_to_file(args.output, features, args.descriptor)
    print("Success!")


if __name__ == "__main__":
    main()
