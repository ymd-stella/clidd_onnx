#!/usr/bin/env python3
"""Download and curate the CC BY 4.0 image dataset (18,000 images, ~73% outdoor / ~27% indoor)
used to build the CLIDD FBoW v1.1.0 vocabularies."""

import argparse
import concurrent.futures
import json
import os
import subprocess
import tarfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

S3_BASE = "https://boreas.s3.us-west-2.amazonaws.com"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

BOREAS_SEQS = [
    ("boreas-2021-06-29-18-53", 2000, "summer evening"),
    ("boreas-2021-09-09-15-28", 2000, "autumn sunny"),
    ("boreas-2021-02-02-14-07", 2000, "winter snow"),
    ("boreas-2021-04-15-18-55", 2000, "spring evening"),
]

TARTANAIR_OUTDOOR = [
    ("seasonsforest", 1100),
    ("seasidetown", 1100),
    ("oldtown", 1100),
    ("japanesealley", 1100),
]

TARTANAIR_INDOOR = [
    ("office", 1600),
]

TUMVI_SEQS = [
    ("dataset-corridor1_512_16.tar", 1500, "indoor corridor"),
    ("dataset-room1_512_16.tar", 1000, "indoor room"),
    ("dataset-slides1_512_16.tar", 1500, "mixed indoor/outdoor courtyard"),
]


def select_evenly(items: list, k: int) -> list:
    n = len(items)
    if n <= k:
        return list(items)
    if k <= 1:
        return [items[0]]
    return [items[int(round(i * (n - 1) / (k - 1)))] for i in range(k)]


def count_images(directory: str) -> int:
    if not os.path.isdir(directory):
        return 0
    return sum(1 for f in os.listdir(directory) if f.lower().endswith((".jpg", ".jpeg", ".png")))


def list_s3_camera_keys(seq: str) -> list:
    keys = []
    token = None
    while True:
        params = {"list-type": "2", "prefix": f"{seq}/camera/", "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        url = f"{S3_BASE}/?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(url, timeout=30) as r:
            root = ET.fromstring(r.read())
        for c in root.findall(".//s3:Contents/s3:Key", S3_NS):
            if c.text and c.text.lower().endswith(".png"):
                keys.append(c.text)
        trunc = root.find(".//s3:IsTruncated", S3_NS)
        if trunc is not None and trunc.text == "true":
            nt = root.find(".//s3:NextContinuationToken", S3_NS)
            token = nt.text if nt is not None else None
            if not token:
                break
        else:
            break
    keys.sort()
    return keys


def fetch_and_save_boreas_frame(args) -> bool:
    key, dst_path, max_side_cap, jpeg_quality = args
    if os.path.exists(dst_path) and os.path.getsize(dst_path) > 1024:
        return True
    url = f"{S3_BASE}/{key}"
    import cv2
    import numpy as np

    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                raw = r.read()
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                continue
            if max_side_cap > 0:
                h, w = img.shape[:2]
                max_side = max(h, w)
                if max_side > max_side_cap:
                    scale = float(max_side_cap) / float(max_side)
                    img = cv2.resize(
                        img,
                        (int(round(w * scale)), int(round(h * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
            ok_enc, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            if not ok_enc:
                continue
            tmp_p = dst_path + ".tmp"
            with open(tmp_p, "wb") as f:
                f.write(buf.tobytes())
            os.replace(tmp_p, dst_path)
            return True
        except Exception as e:
            if attempt == 2:
                print(f"  WARN failed {key}: {e}", flush=True)
                return False
            time.sleep(1.0 + attempt)
    return False


def download_boreas(out_root: str, max_side: int, jpeg_quality: int, workers: int, manifest: list):
    import cv2  # noqa: F401  (fail fast if OpenCV is missing)

    for seq, target, desc in BOREAS_SEQS:
        rel_dir = os.path.join("boreas", seq)
        dst_dir = os.path.join(out_root, rel_dir)
        os.makedirs(dst_dir, exist_ok=True)
        existing = count_images(dst_dir)
        if existing >= target:
            print(f"[Boreas] {seq}: already have {existing} images, skipping", flush=True)
            manifest.append(
                {
                    "dataset": "Boreas",
                    "license": "CC BY 4.0",
                    "subset": seq,
                    "category": "outdoor",
                    "description": desc,
                    "url": f"{S3_BASE}/{seq}/camera/",
                    "count": existing,
                    "dir": rel_dir,
                }
            )
            continue
        print(f"[Boreas] Listing {seq}/camera/ ...", flush=True)
        keys = list_s3_camera_keys(seq)
        print(f"[Boreas] {seq}: found {len(keys)} PNGs, sampling {target}", flush=True)
        chosen = select_evenly(keys, target)
        tasks = [
            (
                k,
                os.path.join(dst_dir, os.path.splitext(os.path.basename(k))[0] + ".jpg"),
                max_side,
                jpeg_quality,
            )
            for k in chosen
        ]
        ok = 0
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for i, res in enumerate(ex.map(fetch_and_save_boreas_frame, tasks), 1):
                if res:
                    ok += 1
                if i % 400 == 0 or i == len(tasks):
                    print(f"  [Boreas] {seq}: {i}/{len(tasks)} (ok={ok}, elapsed={time.monotonic() - t0:.1f}s)", flush=True)
        n_final = count_images(dst_dir)
        manifest.append(
            {
                "dataset": "Boreas",
                "license": "CC BY 4.0",
                "subset": seq,
                "category": "outdoor",
                "description": desc,
                "url": f"{S3_BASE}/{seq}/camera/",
                "count": n_final,
                "dir": rel_dir,
            }
        )


def curl_download(url: str, dst_path: str):
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    cmd = ["curl", "-fL", "--retry", "3", "--retry-delay", "3", "-sS", "-C", "-", "-o", dst_path, url]
    print(f"  Downloading {url} -> {dst_path} ...", flush=True)
    t0 = time.monotonic()
    subprocess.run(cmd, check=True)
    sz_mb = os.path.getsize(dst_path) / (1024 * 1024)
    print(f"  Downloaded {sz_mb:.1f} MB in {time.monotonic() - t0:.1f}s", flush=True)


def download_tartanair(out_root: str, tmp_root: str, env_list: list, category: str, manifest: list):
    for env, target in env_list:
        rel_dir = os.path.join(f"tartanair_{category}", env)
        dst_dir = os.path.join(out_root, rel_dir)
        os.makedirs(dst_dir, exist_ok=True)
        existing = count_images(dst_dir)
        url = f"https://huggingface.co/datasets/theairlabcmu/tartanair/resolve/main/{env}/Easy/image_left.zip"
        if existing >= target:
            print(f"[TartanAir] {env}: already have {existing} images, skipping", flush=True)
            manifest.append(
                {
                    "dataset": "TartanAir",
                    "license": "CC BY 4.0",
                    "subset": f"{env}/Easy",
                    "category": category,
                    "url": url,
                    "count": existing,
                    "dir": rel_dir,
                }
            )
            continue
        zip_path = os.path.join(tmp_root, f"tartanair_{env}_image_left.zip")
        curl_download(url, zip_path)
        print(f"  [TartanAir] Extracting {target} strided frames from {zip_path} ...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = sorted(
                n
                for n in zf.namelist()
                if n.lower().endswith((".png", ".jpg", ".jpeg")) and "/image_left/" in n and not n.endswith("/")
            )
            chosen = select_evenly(names, target)
            for idx, name in enumerate(chosen):
                out_p = os.path.join(dst_dir, f"{idx:05d}_{os.path.basename(name)}")
                with zf.open(name) as src, open(out_p, "wb") as dst:
                    dst.write(src.read())
        os.remove(zip_path)
        n_final = count_images(dst_dir)
        print(f"  [TartanAir] {env}: extracted {n_final} frames (zip removed)", flush=True)
        manifest.append(
            {
                "dataset": "TartanAir",
                "license": "CC BY 4.0",
                "subset": f"{env}/Easy",
                "category": category,
                "url": url,
                "count": n_final,
                "dir": rel_dir,
            }
        )


def download_tumvi(out_root: str, tmp_root: str, manifest: list):
    for tar_name, target, desc in TUMVI_SEQS:
        seq = tar_name.replace("dataset-", "").replace("_512_16.tar", "")
        rel_dir = os.path.join("tumvi", seq)
        dst_dir = os.path.join(out_root, rel_dir)
        os.makedirs(dst_dir, exist_ok=True)
        existing = count_images(dst_dir)
        url = f"https://vision.in.tum.de/tumvi/exported/euroc/512_16/{tar_name}"
        category = "indoor" if "outdoor" not in desc else "mixed"
        if existing >= target:
            print(f"[TUM-VI] {seq}: already have {existing} images, skipping", flush=True)
            manifest.append(
                {
                    "dataset": "TUM-VI",
                    "license": "CC BY 4.0",
                    "subset": seq,
                    "category": category,
                    "description": desc,
                    "url": url,
                    "count": existing,
                    "dir": rel_dir,
                }
            )
            continue
        tar_path = os.path.join(tmp_root, tar_name)
        curl_download(url, tar_path)
        print(f"  [TUM-VI] Indexing {tar_path} ...", flush=True)
        with tarfile.open(tar_path, "r") as tf:
            members = [
                m
                for m in tf.getmembers()
                if m.isfile() and "/mav0/cam0/data/" in m.name and m.name.lower().endswith(".png")
            ]
            members.sort(key=lambda m: m.name)
            chosen = select_evenly(members, target)
            for idx, m in enumerate(chosen):
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                out_p = os.path.join(dst_dir, f"{idx:05d}_{os.path.basename(m.name)}")
                with open(out_p, "wb") as dst:
                    dst.write(fobj.read())
        os.remove(tar_path)
        n_final = count_images(dst_dir)
        print(f"  [TUM-VI] {seq}: extracted {n_final} frames (tar removed)", flush=True)
        manifest.append(
            {
                "dataset": "TUM-VI",
                "license": "CC BY 4.0",
                "subset": seq,
                "category": category,
                "description": desc,
                "url": url,
                "count": n_final,
                "dir": rel_dir,
            }
        )


def main():
    parser = argparse.ArgumentParser(description="Prepare CC BY 4.0 outdoor/indoor dataset for FBoW v1.1.0 vocabularies")
    parser.add_argument("--output-dir", type=str, default="./fbow_v1_1_data", help="Destination dataset directory")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("boreas", "tartanair_outdoor", "tumvi", "tartanair_indoor"),
        default=["boreas", "tartanair_outdoor", "tumvi", "tartanair_indoor"],
        help="Dataset groups to download",
    )
    parser.add_argument("--boreas-max-side", type=int, default=1280, help="Resize cap for Boreas images (0 = keep original)")
    parser.add_argument("--jpeg-quality", type=int, default=95, help="JPEG quality for saved Boreas images")
    parser.add_argument("--workers", type=int, default=16, help="Parallel download threads for Boreas")
    args = parser.parse_args()

    out_root = os.path.abspath(args.output_dir)
    tmp_root = os.path.join(out_root, "_tmp")
    os.makedirs(out_root, exist_ok=True)
    os.makedirs(tmp_root, exist_ok=True)

    manifest = []
    if "boreas" in args.datasets:
        download_boreas(out_root, args.boreas_max_side, args.jpeg_quality, args.workers, manifest)
    if "tartanair_outdoor" in args.datasets:
        download_tartanair(out_root, tmp_root, TARTANAIR_OUTDOOR, "outdoor", manifest)
    if "tumvi" in args.datasets:
        download_tumvi(out_root, tmp_root, manifest)
    if "tartanair_indoor" in args.datasets:
        download_tartanair(out_root, tmp_root, TARTANAIR_INDOOR, "indoor", manifest)

    all_imgs = []
    for entry in manifest:
        rel_d = entry["dir"]
        abs_d = os.path.join(out_root, rel_d)
        for fn in sorted(os.listdir(abs_d)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                all_imgs.append(os.path.join(rel_d, fn))

    list_path = os.path.join(out_root, "image_list.txt")
    with open(list_path, "w", encoding="utf-8") as f:
        for p in all_imgs:
            f.write(p + "\n")

    tot = sum(e["count"] for e in manifest)
    n_out = sum(e["count"] for e in manifest if e["category"] == "outdoor")
    n_mix = sum(e["count"] for e in manifest if e["category"] == "mixed")
    n_in = sum(e["count"] for e in manifest if e["category"] == "indoor")
    summary = {
        "total_images": tot,
        "outdoor": n_out,
        "mixed_indoor_outdoor": n_mix,
        "indoor": n_in,
        "outdoor_ratio_pct": round(100.0 * (n_out + 0.5 * n_mix) / max(1, tot), 1),
        "subsets": manifest,
    }
    manifest_path = os.path.join(out_root, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    print("\n=== DATASET PREPARATION COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
