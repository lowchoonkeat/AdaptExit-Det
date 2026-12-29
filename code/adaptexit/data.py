"""Image / label loading with a square 640x640 letterbox (anchors 6400/1600/400)."""
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SKU_ROOT = REPO_ROOT / "data" / "SKU-110K"


def read_list(split: str):
    """Image paths of a split in the order of <split>.txt."""
    return [SKU_ROOT / l.strip()[2:] for l in open(SKU_ROOT / f"{split}.txt", encoding="utf-8") if l.strip()]


def label_path(img_path: Path) -> Path:
    return SKU_ROOT / "labels" / (Path(img_path).stem + ".txt")


def letterbox(img, size: int = 640, color: int = 114):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(color,) * 3)
    return img, r, (left, top)


def load_image(path, size: int = 640, device="cuda"):
    """-> (tensor (1,3,size,size) float32 RGB 0-1, meta dict with ratio/pad/orig_shape)."""
    im = cv2.imread(str(path))
    if im is None:  # a few SKU-110K JPEGs (e.g. train_924) are truncated; fall back to PIL which tolerates that
        from PIL import Image, ImageFile
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        im = np.ascontiguousarray(np.asarray(Image.open(str(path)).convert("RGB"))[:, :, ::-1])
    assert im is not None, path
    h0, w0 = im.shape[:2]
    im, r, pad = letterbox(im, size)
    t = torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1))).float().div_(255).unsqueeze(0)
    return t.to(device), {"ratio": r, "pad": pad, "orig_shape": (h0, w0)}


def load_gt(path, meta) -> np.ndarray:
    """GT boxes in letterboxed pixel xyxy, shape (n,4) (single class)."""
    lp = label_path(path)
    if not lp.exists() or lp.stat().st_size == 0:
        return np.zeros((0, 4), np.float32)
    a = np.loadtxt(lp, ndmin=2, dtype=np.float32)
    h0, w0 = meta["orig_shape"]
    cx, cy, bw, bh = a[:, 1] * w0, a[:, 2] * h0, a[:, 3] * w0, a[:, 4] * h0
    r, (px, py) = meta["ratio"], meta["pad"]
    x1, y1, x2, y2 = (cx - bw / 2) * r + px, (cy - bh / 2) * r + py, (cx + bw / 2) * r + px, (cy + bh / 2) * r + py
    return np.stack([x1, y1, x2, y2], 1).astype(np.float32)
