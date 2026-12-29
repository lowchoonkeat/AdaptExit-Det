"""Download (resumable), verify, extract and convert SKU-110K to single-class YOLO format.

Conversion logic follows ultralytics/cfg/datasets/SKU-110K.yaml (8.4.x):
  annotations_{train,val,test}.csv -> labels/<img>.txt (class 0, normalized xywh, 5 decimals)
  {train,val,test}.txt image lists ("./images/<name>")
All paths live under <repository root>/data. Run with the project venv:
  python prepare_sku110k.py [--skip-download] [--skip-extract] [--skip-convert] [--stats-only]
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data"
URL = "http://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz"
TARBALL = DATA / "SKU110K_fixed.tar.gz"
ROOT = DATA / "SKU-110K"
NAMES = ["image", "x1", "y1", "x2", "y2", "class", "image_width", "image_height"]
SPLITS = ["train", "val", "test"]


def sha256(path, bs=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(bs):
            h.update(chunk)
    return h.hexdigest()


def download():
    # resumable download via curl (-C -)
    subprocess.run(["curl", "-L", "-C", "-", "--retry", "20", "--retry-delay", "5", "-sS",
                    "-o", str(TARBALL), URL], check=True)


def extract():
    tmp = DATA / "_extract_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    with tarfile.open(TARBALL, "r:gz") as tf:
        tf.extractall(tmp)  # trusted: official dataset archive, extracted into an isolated dir
    src = tmp / "SKU110K_fixed"
    if ROOT.exists():
        shutil.rmtree(ROOT)
    src.rename(ROOT)
    shutil.rmtree(tmp, ignore_errors=True)


def read_ann(split):
    return pd.read_csv(ROOT / "annotations" / f"annotations_{split}.csv", header=None, names=NAMES)


def convert():
    (ROOT / "labels").mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        df = read_ann(split)
        images = df["image"].unique()
        images = np.sort(images)  # same as np.unique in the official script
        with open(ROOT / f"{split}.txt", "w", encoding="utf-8") as f:
            f.writelines(f"./images/{s}\n" for s in images)
        for im, g in df.groupby("image", sort=False):
            w = g["image_width"].to_numpy(float)
            h = g["image_height"].to_numpy(float)
            x1, y1, x2, y2 = (g[c].to_numpy(float) for c in ("x1", "y1", "x2", "y2"))
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            with open((ROOT / "labels" / im).with_suffix(".txt"), "w", encoding="utf-8") as f:
                for a, b, c, d in zip(cx, cy, bw, bh):
                    f.write(f"0 {a:.5f} {b:.5f} {c:.5f} {d:.5f}\n")
        print(f"converted {split}: {len(images)} images")


def write_yaml():
    p = REPO_ROOT / "code" / "sku110k.yaml"
    p.write_text(
        "# SKU-110K single-class YOLO format (converted by prepare_sku110k.py)\n"
        f"path: {ROOT.as_posix()}\n"
        "train: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: object\n",
        encoding="utf-8")


def dist(a):
    a = np.asarray(a, float)
    q = np.percentile(a, [0, 5, 25, 50, 75, 95, 100]).tolist()
    return dict(n=int(a.size), mean=float(a.mean()), std=float(a.std()),
                min=q[0], p5=q[1], p25=q[2], median=q[3], p75=q[4], p95=q[5], max=q[6])


def stats():
    out = {"source": URL, "imgsz_letterbox": 640, "splits": {}}
    expected = {"train": 8219, "val": 588, "test": 2936}
    for split in SPLITS:
        df = read_ann(split)
        lst = [l.strip() for l in open(ROOT / f"{split}.txt", encoding="utf-8")]
        n_img_files = sum((ROOT / l[2:]).exists() for l in lst)
        n_lbl_files = sum((ROOT / "labels" / Path(l).name).with_suffix(".txt").exists() for l in lst)
        # 640 letterbox: scale = 640 / max(W, H); area scales by scale^2 (px^2)
        W, H = df["image_width"].to_numpy(float), df["image_height"].to_numpy(float)
        s = 640.0 / np.maximum(W, H)
        bw, bh = (df["x2"] - df["x1"]).to_numpy(float) * s, (df["y2"] - df["y1"]).to_numpy(float) * s
        area = bw * bh
        n = area.size
        per_img = df.groupby("image").size().to_numpy()
        out["splits"][split] = {
            "expected_images": expected[split],
            "images_in_list": len(lst),
            "image_files_found": int(n_img_files),
            "label_files_found": int(n_lbl_files),
            "n_boxes": int(n),
            "gt_per_image": dist(per_img),
            "box_area_640_px2": dist(area),
            "area_fraction": {
                "small_lt_32sq": float((area < 32 ** 2).sum() / n),
                "medium_32sq_96sq": float(((area >= 32 ** 2) & (area <= 96 ** 2)).sum() / n),
                "large_gt_96sq": float((area > 96 ** 2).sum() / n),
            },
            "box_sqrt_area_640_px": dist(np.sqrt(area)),
        }
    (REPO_ROOT / "results").mkdir(exist_ok=True)
    (REPO_ROOT / "results" / "dataset_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: {kk: v[kk] for kk in ("images_in_list", "image_files_found", "label_files_found", "n_boxes", "area_fraction")}
                      for k, v in out["splits"].items()}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--skip-convert", action="store_true")
    ap.add_argument("--stats-only", action="store_true")
    a = ap.parse_args()
    if not a.stats_only:
        if not a.skip_download:
            download()
        print("sha256", sha256(TARBALL))
        if not a.skip_extract:
            extract()
        if not a.skip_convert:
            convert()
        write_yaml()
    stats()
