"""Stop-and-resume execution of a YOLOv8 DetectionModel with truncated detect inputs.

YOLOv8n graph (module idx): 0-9 backbone (SPPF=9), 10-15 top-down FPN (F3 = out of 15),
16-18 bottom-up PAN (F4 = out of 18), 19-21 bottom-up PAN (F5 = out of 21), 22 = Detect([15,18,21]).

Paths (paper Eq. 1):
    P3   = Detect(F3, 0,  0 )   -- only modules 0-15 executed
    P4   = Detect(F3, F4, 0 )   -- only modules 0-18 executed
    Full = Detect(F3, F4, F5)   -- modules 0-21
Zero tensors have the shape/dtype/device of the real feature maps.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression

PATHS = ("P3", "P4", "Full")
STOP_IDX = {"P3": 15, "P4": 18, "Full": 21}
STRIDES = (8, 16, 32)


def anchor_ranges(h: int, w: int):
    """Anchor index intervals [(start,end) ...] for P3/P4/P5 given input height/width (640x640 -> 6400/1600/400)."""
    sizes, hh, ww = [], h, w
    for s in STRIDES:
        sizes.append(math.ceil(h / s) * math.ceil(w / s))
    out, a = [], 0
    for n in sizes:
        out.append((a, a + n))
        a += n
    return out


class TruncatedYOLO:
    def __init__(self, net, device=None):
        self.net = net.eval()
        if device is not None:
            self.net.to(device)
        self.layers = self.net.model
        self.detect = self.layers[-1]
        self.detect_idx = len(self.layers) - 1
        self.src = list(self.detect.f)            # [15, 18, 21]
        self.save = set(self.net.save)
        assert self.src == [STOP_IDX["P3"], STOP_IDX["P4"], STOP_IDX["Full"]], self.src
        # input channels of each pyramid level (from the first conv of each box branch)
        self.ch = [self.detect.cv2[i][0].conv.in_channels for i in range(3)]
        self.nc = self.detect.nc

    # ---------------------------------------------------------------- execution
    @torch.no_grad()
    def run_to(self, x, stop_idx: int, cache: dict | None = None) -> dict:
        """Execute modules up to and including `stop_idx`, resuming from `cache` if given.

        cache = {'y': list of saved module outputs (None if not in save), 'x': last output, 'n': #modules done}.
        Follows ultralytics BaseModel._predict_once (m.f routing, `save` list).
        """
        assert stop_idx < self.detect_idx, "Detect is applied separately via decode()"
        if cache is None:
            cache = {"y": [None] * len(self.layers), "x": x, "n": 0}
        y = cache["y"]
        for i in range(cache["n"], stop_idx + 1):
            m = self.layers[i]
            xi = cache["x"]
            if m.f != -1:
                xi = y[m.f] if isinstance(m.f, int) else [xi if j == -1 else y[j] for j in m.f]
            out = m(xi)
            y[i] = out if i in self.save else None
            cache["x"] = out
        cache["n"] = max(cache["n"], stop_idx + 1)
        return cache

    def feature(self, cache: dict, level: int):
        """level 0/1/2 -> F3/F4/F5 from cache (must have been computed)."""
        f = cache["y"][self.src[level]]
        assert f is not None, f"feature level {level} not computed yet"
        return f

    def zeros_for(self, level: int, ref: torch.Tensor):
        """Zero tensor with the shape of pyramid level `level`, derived from F3 (ref, level 0)."""
        b, _, h, w = ref.shape
        for _ in range(level):
            h, w = math.ceil(h / 2), math.ceil(w / 2)
        return torch.zeros(b, self.ch[level], h, w, dtype=ref.dtype, device=ref.device)

    @torch.no_grad()
    def decode(self, feats: list) -> torch.Tensor:
        """Shared Detect head on 3 feature maps -> (B, 4+nc, A) decoded predictions (xywh, sigmoid scores)."""
        out = self.detect(list(feats))
        return out[0] if isinstance(out, (tuple, list)) else out

    def build_feats(self, path: str, cache: dict):
        F3 = self.feature(cache, 0)
        if path == "P3":
            return [F3, self.zeros_for(1, F3), self.zeros_for(2, F3)]
        F4 = self.feature(cache, 1)
        if path == "P4":
            return [F3, F4, self.zeros_for(2, F3)]
        return [F3, F4, self.feature(cache, 2)]

    # ---------------------------------------------------------------- paths
    @torch.no_grad()
    def run_path(self, x, path: str):
        """Independent single-path execution (P3: modules 0-15 only; P4: 0-18; Full: 0-21). Returns (y, cache)."""
        cache = self.run_to(x, STOP_IDX[path])
        return self.decode(self.build_feats(path, cache)), cache

    @torch.no_grad()
    def detect_paths(self, x) -> dict:
        """All three paths with stop-and-resume reuse. Returns {'P3','P4','Full': y, 'F3','F4','F5': features}."""
        cache = self.run_to(x, 15)
        res = {"P3": self.decode(self.build_feats("P3", cache)), "F3": self.feature(cache, 0)}
        self.run_to(x, 18, cache)
        res["P4"] = self.decode(self.build_feats("P4", cache))
        res["F4"] = self.feature(cache, 1)
        self.run_to(x, 21, cache)
        res["Full"] = self.decode(self.build_feats("Full", cache))
        res["F5"] = self.feature(cache, 2)
        return res

    # ---------------------------------------------------------------- post-processing
    def postprocess(self, y: torch.Tensor, imgsz_hw, conf: float = 0.001, iou: float = 0.7,
                    max_det: int = 1000, agnostic: bool = False, only_p3p4: bool = False):
        """NMS (ultralytics non_max_suppression, single class) + source scale of every kept box.

        Returns list (per image) of dicts: {'dets': (n,6) xyxy,conf,cls ; 'scale': (n,) long in {0:P3,1:P4,2:P5}}.
        only_p3p4=True decodes only the P3+P4 anchors (drops the P5 anchor block) -- used for the zero-fill analysis.
        """
        rngs = anchor_ranges(*imgsz_hw)
        if only_p3p4:
            y = y[:, :, : rngs[1][1]]
        outs, keeps = non_max_suppression(y.clone(), conf_thres=conf, iou_thres=iou, agnostic=agnostic,
                                          max_det=max_det, nc=self.nc, return_idxs=True)
        res = []
        for o, k in zip(outs, keeps):
            scale = torch.full_like(k, 2)
            scale[k < rngs[1][1]] = 1
            scale[k < rngs[0][1]] = 0
            res.append({"dets": o, "scale": scale})
        return res


def load_truncated(weights, device="cuda"):
    """Load a checkpoint path (best.pt / yolov8n.pt) -> TruncatedYOLO (fp32, eval, fused=False)."""
    yolo = YOLO(str(weights))
    net = yolo.model.float()
    return TruncatedYOLO(net, device=device)
