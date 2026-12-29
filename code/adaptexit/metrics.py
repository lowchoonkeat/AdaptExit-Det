"""mAP with the same matching / AP code as Ultralytics' DetectionValidator (single class)."""
import numpy as np
import torch
from ultralytics.utils.metrics import _match_iou, ap_per_class, box_iou

IOUV = np.linspace(0.5, 0.95, 10)


class MapAccumulator:
    def __init__(self):
        self.tp, self.conf, self.n_gt = [], [], 0

    def add(self, pred_xyxy, pred_conf, gt_xyxy):
        """pred_xyxy (n,4), pred_conf (n,), gt_xyxy (m,4) as numpy/torch."""
        pb = torch.as_tensor(pred_xyxy, dtype=torch.float32).reshape(-1, 4)
        pc = np.asarray(pred_conf, dtype=np.float32).reshape(-1)
        gb = torch.as_tensor(gt_xyxy, dtype=torch.float32).reshape(-1, 4)
        self.n_gt += len(gb)
        if len(pb) == 0:
            return
        if len(gb) == 0:
            tp = np.zeros((len(pb), 10), bool)
        else:
            iou = box_iou(gb, pb).cpu().numpy()  # (labels, dets)
            tp = _match_iou(iou, IOUV)
        self.tp.append(np.asarray(tp, bool))
        self.conf.append(pc)

    def compute(self):
        """-> (mAP50, mAP50-95, P, R)"""
        if self.n_gt == 0 or not self.tp:
            return 0.0, 0.0, 0.0, 0.0
        tp, conf = np.concatenate(self.tp), np.concatenate(self.conf)
        cls = np.zeros(len(conf), dtype=np.int64)
        tcls = np.zeros(self.n_gt, dtype=np.int64)
        res = ap_per_class(tp, conf, cls, tcls)
        ap = res[5]  # (nc, 10)
        return float(ap[0, 0]), float(ap[0].mean()), float(res[2][0]), float(res[3][0])


# =====================================================================================================
# mAP implementation = Ultralytics `ap_per_class` (101-point COCO-style interpolation,
# greedy IoU matching `_match_iou`, single class) -- the same code the Ultralytics validator uses.
# Bootstrap uses the same `compute_ap` on weighted cumulative TP/FP curves; the COCO size-stratified AP
# (AP_S/AP_M/AP_L) uses pycocotools on the letterboxed 640x640 boxes.
# =====================================================================================================
from ultralytics.utils.metrics import compute_ap  # noqa: E402

ROUTE_KEYS = ("P3", "P4", "Full")


def tp_for(dets, gt) -> np.ndarray:
    """TP matrix (n_det, 10) of confidence-sorted detections `dets` (n,6: xyxy,conf,cls) against GT boxes (m,4)."""
    n = len(dets)
    if n == 0:
        return np.zeros((0, 10), bool)
    if len(gt) == 0:
        return np.zeros((n, 10), bool)
    pb = torch.as_tensor(np.asarray(dets)[:, :4], dtype=torch.float32)
    gb = torch.as_tensor(gt, dtype=torch.float32).reshape(-1, 4)
    iou = box_iou(gb, pb).cpu().numpy()
    return np.asarray(_match_iou(iou, IOUV), bool)


def ap_from_tp(tp, conf, n_gt):
    """(mAP50, mAP50-95, P, R) from concatenated TP matrix / confidences (single class)."""
    if n_gt == 0 or len(conf) == 0:
        return 0.0, 0.0, 0.0, 0.0
    res = ap_per_class(tp, conf, np.zeros(len(conf), np.int64), np.zeros(n_gt, np.int64))
    ap = res[5]
    return float(ap[0, 0]), float(ap[0].mean()), float(res[2][0]), float(res[3][0])


class Evaluator:
    """mAP of an arbitrary per-image routing over cached per-path predictions (route is evaluated exactly:
    the per-image outputs of the routed path are concatenated and scored with `ap_per_class`)."""

    def __init__(self, recs, keys=ROUTE_KEYS, idx=None):
        self.idx = np.arange(len(recs)) if idx is None else np.asarray(idx, int)
        self.n = len(self.idx)
        self.gt_per_img = np.array([len(recs[i]["gt"]) for i in self.idx])
        self.n_gt = int(self.gt_per_img.sum())
        self.tp, self.conf, self.img = {}, {}, {}
        for k in keys:
            tps, confs, imgs = [], [], []
            for j, i in enumerate(self.idx):
                r = recs[i]
                tp = r["tp"][k]
                if len(tp):
                    tps.append(tp)
                    confs.append(np.asarray(r[k]["dets"][:, 4], np.float32))
                    imgs.append(np.full(len(tp), j, np.int32))
            self.tp[k] = np.concatenate(tps) if tps else np.zeros((0, 10), bool)
            self.conf[k] = np.concatenate(confs) if confs else np.zeros(0, np.float32)
            self.img[k] = np.concatenate(imgs) if imgs else np.zeros(0, np.int32)

    def system(self, route=None, key=None):
        """(tp, conf, img) of a fixed key or of a routed system (route[j] in {0,1,2} -> P3/P4/Full)."""
        if key is not None:
            return self.tp[key], self.conf[key], self.img[key]
        route = np.asarray(route)
        parts = []
        for r, k in enumerate(ROUTE_KEYS):
            m = route[self.img[k]] == r
            parts.append((self.tp[k][m], self.conf[k][m], self.img[k][m]))
        return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
                np.concatenate([p[2] for p in parts]))

    def map(self, route=None, key=None):
        tp, conf, _ = self.system(route, key)
        return ap_from_tp(tp, conf, self.n_gt)

    def n_dets(self, route=None, key=None) -> int:
        return len(self.system(route, key)[1])


def _weighted_ap(tp_col, w, n_gt_w):
    nz = w > 0
    wv = w[nz]
    t = tp_col[nz]
    ctp = np.cumsum(wv * t)
    cfp = np.cumsum(wv * (~t))
    recall = ctp / max(n_gt_w, 1e-9)
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    return compute_ap(recall, precision)[0]


def bootstrap_ap(system, gt_per_img, B=1000, seed=0, cols=(0,)):
    """Image-level bootstrap of AP.  Resample b uses np.random.default_rng(seed*1_000_003+b) -> multinomial image
    counts, identical for every system (paired).  Returns array (B, len(cols)); col 0 = AP@0.5, 'all' = mean of 10."""
    tp, conf, img = system
    order = np.argsort(-conf, kind="stable")
    tp, img = tp[order], img[order]
    n = len(gt_per_img)
    out = np.zeros((B, len(cols)))
    for b in range(B):
        cnt = np.bincount(np.random.default_rng(seed * 1_000_003 + b).integers(0, n, n), minlength=n)
        w = cnt[img].astype(np.float64)
        ngw = float((cnt * gt_per_img).sum())
        for ci, c in enumerate(cols):
            if c == "all":
                out[b, ci] = np.mean([_weighted_ap(tp[:, j], w, ngw) for j in range(10)])
            else:
                out[b, ci] = _weighted_ap(tp[:, c], w, ngw)
    return out


def ci95(x):
    x = np.asarray(x)
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def per_image_ap50(rec, key="Full"):
    """AP@0.5 of a single image (nan if the image has no GT)."""
    n_gt = len(rec["gt"])
    if n_gt == 0:
        return float("nan")
    tp = rec["tp"][key][:, 0]
    if len(tp) == 0:
        return 0.0
    ctp = np.cumsum(tp)
    return float(compute_ap(ctp / n_gt, ctp / np.arange(1, len(tp) + 1))[0])


def coco_size_ap(recs, route=None, key=None, idx=None, max_det=1000):
    """COCO-style AP by object size (areas in letterboxed-640 px^2: S<32^2, M 32^2-96^2, L>96^2) with pycocotools.
    Returns {'all','S','M','L'} -> {'AP50-95','AP50'} plus GT counts per size."""
    import contextlib
    import io
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    idx = np.arange(len(recs)) if idx is None else np.asarray(idx, int)
    images, anns, dets = [], [], []
    aid = 1
    sizes = {"S": 0, "M": 0, "L": 0}
    for j, i in enumerate(idx):
        r = recs[i]
        images.append({"id": j, "width": 640, "height": 640})
        for b in np.asarray(r["gt"], float).reshape(-1, 4):
            w, h = b[2] - b[0], b[3] - b[1]
            area = w * h
            anns.append({"id": aid, "image_id": j, "category_id": 1, "bbox": [b[0], b[1], w, h], "area": area,
                         "iscrowd": 0})
            aid += 1
            sizes["S" if area < 32 ** 2 else "M" if area <= 96 ** 2 else "L"] += 1
        k = key if key is not None else ROUTE_KEYS[int(route[j])]
        d = np.asarray(r[k]["dets"], float)[:max_det]
        for b in d:
            dets.append({"image_id": j, "category_id": 1, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
                         "score": float(b[4])})
    res = {"gt_counts": sizes}
    if not anns or not dets:
        return {**res, **{a: {"AP50-95": 0.0, "AP50": 0.0} for a in ("all", "S", "M", "L")}}
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "object"}]}
        gt.createIndex()
        dt = gt.loadRes(dets)
        E = COCOeval(gt, dt, "bbox")
        E.params.maxDets = [1, 10, max_det]
        E.evaluate()
        E.accumulate()
    P = E.eval["precision"]  # T,R,K,A,M
    for ai, name in enumerate(("all", "S", "M", "L")):
        p = P[:, :, 0, ai, -1]
        p50 = P[0, :, 0, ai, -1]
        res[name] = {"AP50-95": float(p[p > -1].mean()) if (p > -1).any() else float("nan"),
                     "AP50": float(p50[p50 > -1].mean()) if (p50 > -1).any() else float("nan")}
    return res
