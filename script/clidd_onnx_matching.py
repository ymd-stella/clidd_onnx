#!/usr/bin/env python3
"""Match CLIDD ONNX features between two images and visualize RANSAC inliers."""
import argparse
import os
import time

import cv2
import numpy as np

from clidd_onnx_extract import create_ort_session, extract_clidd_onnx


def draw_matches_side_by_side(img1_bgr, img2_bgr, mkpts0, mkpts1, inlier_mask, title):
    h1, w1 = img1_bgr.shape[:2]
    h2, w2 = img2_bgr.shape[:2]
    H = max(h1, h2)
    canvas = np.zeros((H + 40, w1 + w2, 3), dtype=np.uint8)
    canvas[40 : 40 + h1, :w1] = img1_bgr
    canvas[40 : 40 + h2, w1 : w1 + w2] = img2_bgr

    cv2.putText(canvas, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    for i in range(len(mkpts0)):
        is_inlier = bool(inlier_mask[i]) if inlier_mask is not None else True
        if not is_inlier:
            continue
        p0 = (int(round(mkpts0[i, 0])), int(round(mkpts0[i, 1])) + 40)
        p1 = (int(round(mkpts1[i, 0])) + w1, int(round(mkpts1[i, 1])) + 40)
        cv2.line(canvas, p0, p1, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.circle(canvas, p0, 2, (0, 200, 255), -1)
        cv2.circle(canvas, p1, 2, (0, 200, 255), -1)

    return canvas


def main():
    parser = argparse.ArgumentParser(description="CLIDD ONNX Matching Evaluator")
    parser.add_argument("img1", help="Path to reference image")
    parser.add_argument("img2", help="Path to query image")
    parser.add_argument("--onnx", type=str, default="model/clidd_l64_fp16.onnx", help="Path to CLIDD ONNX model")
    parser.add_argument("--max-keypoints", type=int, default=1024, help="Maximum number of keypoints per image")
    parser.add_argument("--score-thresh", type=float, default=-5.0, help="Score threshold")
    parser.add_argument("--output", type=str, default="matching_result_onnx.png", help="Output visualization path")
    args = parser.parse_args()

    if not os.path.exists(args.onnx):
        raise FileNotFoundError(f"ONNX model not found: {args.onnx}")

    img1_bgr = cv2.imread(args.img1)
    img2_bgr = cv2.imread(args.img2)
    if img1_bgr is None or img2_bgr is None:
        raise RuntimeError("Could not read one or both input images.")

    img1_rgb = cv2.cvtColor(img1_bgr, cv2.COLOR_BGR2RGB)
    img2_rgb = cv2.cvtColor(img2_bgr, cv2.COLOR_BGR2RGB)

    session = create_ort_session(args.onnx)
    # Warm-up
    _ = extract_clidd_onnx(img1_rgb, session, max_keypoints=args.max_keypoints, score_thresh=args.score_thresh)

    t0 = time.perf_counter()
    kp0, desc0, _ = extract_clidd_onnx(img1_rgb, session, max_keypoints=args.max_keypoints, score_thresh=args.score_thresh)
    infer_ms = (time.perf_counter() - t0) * 1000.0
    kp1, desc1, _ = extract_clidd_onnx(img2_rgb, session, max_keypoints=args.max_keypoints, score_thresh=args.score_thresh)

    print(f"[Feature Extraction] {infer_ms:.2f} ms (img1={len(kp0)}, img2={len(kp1)})")

    t1 = time.perf_counter()
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    raw_matches = bf.match(desc0, desc1) if (len(desc0) > 0 and len(desc1) > 0) else []

    mkpts0 = np.float32([kp0[m.queryIdx] for m in raw_matches]).reshape(-1, 2)
    mkpts1 = np.float32([kp1[m.trainIdx] for m in raw_matches]).reshape(-1, 2)

    if len(mkpts0) >= 8:
        _, mask = cv2.findFundamentalMat(mkpts0, mkpts1, cv2.USAC_MAGSAC, 3.0, 0.999, 100000)
        inlier_mask = mask.ravel().astype(bool) if mask is not None else np.zeros(len(mkpts0), dtype=bool)
    else:
        inlier_mask = np.zeros(len(mkpts0), dtype=bool)

    match_ms = (time.perf_counter() - t1) * 1000.0
    inlier_count = int(inlier_mask.sum())
    print(f"[Matching] {match_ms:.2f} ms | Inliers: {inlier_count} / Raw Matches: {len(raw_matches)}")

    title = f"CLIDD ONNX (Inliers: {inlier_count} / Raw Matches: {len(raw_matches)})"
    vis = draw_matches_side_by_side(img1_bgr, img2_bgr, mkpts0, mkpts1, inlier_mask, title)
    cv2.imwrite(args.output, vis)
    print(f"=> saved: {args.output}")


if __name__ == "__main__":
    main()
