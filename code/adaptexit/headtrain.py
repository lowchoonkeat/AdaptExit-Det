"""Offline head training for ablation configurations (E11) from a per-seed calibration cache.

The calibration cache holds, for the seed's 512 calibration images (runs/<run>/calib_images.txt), the pooled F3/F4
vectors and the post-NMS detections of the P3 / P4 / Full paths, so any (hidden width, agreement weights)
configuration can be trained in seconds with exactly the calibrate.py procedure (Adam 1e-3, BCE, 3 epochs, batch 1,
random.Random(seed) shuffling, torch.manual_seed(seed) before head construction).
"""
from __future__ import annotations

import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from adaptexit.agreement import DEFAULT_WEIGHTS, agreement_target  # noqa: E402
from adaptexit.data import SKU_ROOT, load_image  # noqa: E402
from adaptexit.heads import ConfidenceHead  # noqa: E402

CONFIGS = {
    # name: (hidden width (0 = single linear layer), agreement weights (conf, count, IoU))
    "default": (128, DEFAULT_WEIGHTS),
    "h32": (32, DEFAULT_WEIGHTS), "h64": (64, DEFAULT_WEIGHTS), "h256": (256, DEFAULT_WEIGHTS),
    "linear": (0, DEFAULT_WEIGHTS),
    "w_conf": (128, (1.0, 0.0, 0.0)), "w_count": (128, (0.0, 1.0, 0.0)), "w_iou": (128, (0.0, 0.0, 1.0)),
    "w_50_50_0": (128, (0.5, 0.5, 0.0)), "w_50_0_50": (128, (0.5, 0.0, 0.5)), "w_0_50_50": (128, (0.0, 0.5, 0.5)),
    "w_equal": (128, (1 / 3, 1 / 3, 1 / 3)),
}
HEAD_CONFIGS = ["h32", "h64", "default", "h256", "linear"]
WEIGHT_CONFIGS = ["default", "w_conf", "w_count", "w_iou", "w_50_50_0", "w_50_0_50", "w_0_50_50", "w_equal"]


class LinearHead(nn.Module):
    """Capacity-ablation head: GAP -> Linear(C,1) -> sigmoid."""

    def __init__(self, c):
        super().__init__()
        self.fc = nn.Linear(c, 1)

    def logits_from_pooled(self, v):
        return self.fc(v).squeeze(-1)


def make_head(c: int, hidden: int):
    return LinearHead(c) if hidden == 0 else ConfidenceHead(c, hidden)


def build_calib_cache(run: Path, tm, device="cuda", force=False, tag=""):
    """-> dict(names, v3 (n,64), v4 (n,128), dets{P3,P4,Full}: list of (boxes(n,4), conf(n,)))."""
    p = run / f"calib_cache{tag}.pkl"
    if p.exists() and not force:
        return pickle.load(open(p, "rb"))
    names = [l.strip() for l in open(run / "calib_images.txt") if l.strip()]
    out = {"names": names, "v3": [], "v4": [], "dets": {k: [] for k in ("P3", "P4", "Full")}}
    for n in names:
        x, _ = load_image(SKU_ROOT / "images" / n, 640, device)
        with torch.no_grad():
            r = tm.detect_paths(x)
            for q in ("P3", "P4", "Full"):
                d = tm.postprocess(r[q], (640, 640))[0]["dets"].cpu().numpy()
                out["dets"][q].append((d[:, :4], d[:, 4]))
            out["v3"].append(r["F3"].mean((2, 3))[0].cpu().numpy())
            out["v4"].append(r["F4"].mean((2, 3))[0].cpu().numpy())
    out["v3"], out["v4"] = np.stack(out["v3"]), np.stack(out["v4"])
    pickle.dump(out, open(p, "wb"), protocol=4)
    return out


def targets(cc: dict, weights) -> tuple[np.ndarray, np.ndarray]:
    a3, a4 = [], []
    for i in range(len(cc["names"])):
        fb, fc = cc["dets"]["Full"][i]
        for lst, q in ((a3, "P3"), (a4, "P4")):
            b, c = cc["dets"][q][i]
            lst.append(agreement_target(b, c, fb, fc, weights=weights))
    return np.array(a3, np.float32), np.array(a4, np.float32)


def train_heads(cc: dict, hidden: int, weights, seed: int, epochs=3, lr=1e-3, device="cuda"):
    """Replicates calibrate.py.  Returns {'P3': head, 'P4': head} (eval mode, on device)."""
    a3, a4 = targets(cc, weights)
    v3 = torch.as_tensor(cc["v3"], device=device)
    v4 = torch.as_tensor(cc["v4"], device=device)
    t3, t4 = torch.as_tensor(a3, device=device), torch.as_tensor(a4, device=device)
    torch.manual_seed(seed)
    h3, h4 = make_head(64, hidden).to(device), make_head(128, hidden).to(device)
    params = list(h3.parameters()) + list(h4.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    rng = random.Random(seed)
    for _ in range(epochs):
        order = list(range(len(a3)))
        rng.shuffle(order)
        for i in order:
            l3 = Fn.binary_cross_entropy_with_logits(h3.logits_from_pooled(v3[i:i + 1]), t3[i:i + 1])
            l4 = Fn.binary_cross_entropy_with_logits(h4.logits_from_pooled(v4[i:i + 1]), t4[i:i + 1])
            opt.zero_grad()
            (l3 + l4).backward()
            opt.step()
    return {"P3": h3.eval(), "P4": h4.eval()}, {"target_mean_P3": float(a3.mean()), "target_mean_P4": float(a4.mean())}


@torch.no_grad()
def score(head, v: np.ndarray, device="cuda") -> np.ndarray:
    return torch.sigmoid(head.logits_from_pooled(torch.as_tensor(v, device=device))).cpu().numpy().astype(np.float64)
