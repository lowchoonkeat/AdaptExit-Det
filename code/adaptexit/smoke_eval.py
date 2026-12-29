"""Smoke test: P3/P4/Full inference + mAP on a few val images (see cache_predictions.py for the full evaluation).
  python smoke_eval.py --name smoke --n 20
"""
import argparse
import sys
import time
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from adaptexit.data import load_gt, load_image, read_list  # noqa: E402
from adaptexit.heads import build_heads  # noqa: E402
from adaptexit.metrics import MapAccumulator  # noqa: E402
from adaptexit.truncated import load_truncated  # noqa: E402

REPO_ROOT = CODE.parent
ap = argparse.ArgumentParser()
ap.add_argument("--name", default="smoke")
ap.add_argument("--n", type=int, default=20)
a = ap.parse_args()
run = REPO_ROOT / "runs" / a.name
tm = load_truncated(run / "weights" / "best.pt", "cuda")
heads = build_heads("cuda")
ck = torch.load(run / "heads.pt", map_location="cuda")
heads["P3"].load_state_dict(ck["P3"]); heads["P4"].load_state_dict(ck["P4"]); heads.eval()

acc = {k: MapAccumulator() for k in ("P3", "P4", "Full", "P4_indep")}
scores = []
for p in read_list("val")[: a.n]:
    x, meta = load_image(p, 640, "cuda")
    gt = load_gt(p, meta)
    with torch.no_grad():
        r = tm.detect_paths(x)
        scores.append((torch.sigmoid(heads["P3"].logits(r["F3"])).item(), torch.sigmoid(heads["P4"].logits(r["F4"])).item()))
        y4, _ = tm.run_path(x, "P4")
    for k, y in (("P3", r["P3"]), ("P4", r["P4"]), ("Full", r["Full"]), ("P4_indep", y4)):
        d = tm.postprocess(y, (640, 640))[0]["dets"].cpu()
        acc[k].add(d[:, :4], d[:, 4], gt)
for k, v in acc.items():
    m50, m5095, P, R = v.compute()
    print(f"{k:9s} mAP50={m50:.4f} mAP50-95={m5095:.4f} P={P:.3f} R={R:.3f}")
print("head scores (s_P3, s_P4) first 5:", [(round(a, 3), round(b, 3)) for a, b in scores[:5]])
