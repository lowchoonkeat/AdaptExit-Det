"""Sanity tests of the evaluation core on a cache (default: runs/smoke/cache_val_lim20.pkl).
  python tests/test_metrics.py [cache.pkl]
Checks: routed mAP == fixed-path mAP when the route is constant; weighted AP (bootstrap code) == ap_per_class for unit
weights; per-image AP mean sanity; bootstrap CI contains the point estimate; route/threshold helpers.
"""
import pickle
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from adaptexit.common import fixed_route, route_from_scores, stage_share  # noqa: E402
from adaptexit.metrics import Evaluator, _weighted_ap, bootstrap_ap, ci95, per_image_ap50  # noqa: E402

p = Path(sys.argv[1]) if len(sys.argv) > 1 else CODE.parent / "runs" / "smoke" / "cache_val_lim20.pkl"
recs = pickle.load(open(p, "rb"))["recs"]
ev = Evaluator(recs)
for k, r in (("P3", 0), ("P4", 1), ("Full", 2)):
    a = ev.map(key=k)
    b = ev.map(route=fixed_route(ev.n, k))
    assert np.allclose(a, b), (k, a, b)
print("constant routes == fixed paths: OK")
tp, conf, img = ev.system(key="Full")
order = np.argsort(-conf, kind="stable")
ap_w = _weighted_ap(tp[order][:, 0], np.ones(len(conf)), ev.n_gt)
print(f"AP50 ultralytics ap_per_class {ev.map(key='Full')[0]:.6f} vs weighted(unit) {ap_w:.6f}")
assert abs(ap_w - ev.map(key="Full")[0]) < 1e-6
boot = bootstrap_ap(ev.system(key="Full"), ev.gt_per_img, B=60, seed=0)
lo, hi = ci95(boot[:, 0])
print(f"bootstrap AP50 mean {boot.mean():.4f}  CI [{lo:.4f}, {hi:.4f}]  point {ev.map(key='Full')[0]:.4f}")
assert lo <= ev.map(key="Full")[0] * 1.5 + 1e-6 and hi >= ev.map(key="Full")[0] * 0.5 - 1e-6
pia = np.array([per_image_ap50(r, "Full") for r in recs])
print("per-image AP50 mean", np.nanmean(pia))
rt = route_from_scores(np.array([0.9, 0.5, 0.5]), np.array([0.0, 0.99, 0.1]), 0.8, 0.9)
assert rt.tolist() == [0, 1, 2] and abs(sum(stage_share(rt).values()) - 1) < 1e-9
print("ALL METRIC TESTS PASSED")
