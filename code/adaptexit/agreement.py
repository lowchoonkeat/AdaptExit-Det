"""Agreement targets (paper, Eq. 3-6).

Detections are given as dicts/tuples of numpy arrays or tensors:
    boxes (N,4) xyxy, conf (N,)
"""
import numpy as np
import torch
from torchvision.ops import box_iou

EPS = 1e-6
DEFAULT_WEIGHTS = (0.4, 0.3, 0.3)  # (conf, count, IoU)


def _t(x, dtype=torch.float32):
    return torch.as_tensor(x, dtype=dtype)


def r_conf(conf_k, conf_full, eps: float = EPS) -> float:
    ck = float(_t(conf_k).mean()) if len(conf_k) else 0.0
    cf = float(_t(conf_full).mean()) if len(conf_full) else 0.0
    return min(ck, cf) / max(cf, eps)


def r_count(n_k: int, n_full: int) -> float:
    return 1.0 - abs(n_k - n_full) / max(n_full, 1)


def r_iou(boxes_k, boxes_full) -> float:
    n_k = len(boxes_k)
    if n_k == 0 or len(boxes_full) == 0:
        return 0.0
    iou = box_iou(_t(boxes_k), _t(boxes_full))  # (Nk, Nfull)
    return float(iou.max(dim=1).values.sum()) / max(n_k, 1)


def agreement_target(boxes_k, conf_k, boxes_full, conf_full,
                     weights=DEFAULT_WEIGHTS, eps: float = EPS) -> float:
    """a_k per Eq. 6. Both empty -> 1; exactly one empty -> 0."""
    nk, nf = len(conf_k), len(conf_full)
    if nk == 0 and nf == 0:
        return 1.0
    if nk == 0 or nf == 0:
        return 0.0
    wc, wn, wi = weights
    a = (wc * r_conf(conf_k, conf_full, eps)
         + wn * r_count(nk, nf)
         + wi * r_iou(boxes_k, boxes_full))
    return float(np.clip(a, 0.0, 1.0))
