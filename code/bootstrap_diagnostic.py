"""Diagnostic of the image-level paired bootstrap of AP@0.5 (analysis of cached predictions only, no GPU).

For every seed and every comparison pair of code/stats.py, with the same resampling scheme as stats.py
(B resamples, resample b drawn with np.random.default_rng(b); both systems of a pair see the same image multiset):

  (a) difference of 101-point interpolated AP@0.5: point estimate and percentile 95 % CI.  The CI must reproduce
      results/stats_seed{S}.json (asserted, tolerance 1e-6 points);
  (b) the same with the exact area under the precision envelope (no recall interpolation grid);
  (c) share of resamples in which the two systems' maximum recall reaches a different number of the 101 recall
      grid points, mean 101-point difference in those and in the other resamples; per system the mean maximum
      recall and the mean precision at the maximum recall.

All AP values are in percentage points.  Output: <out>/bootstrap_diagnostic.json and .csv

Needs the test caches runs/seed{S}/cache_test.pkl (cache_predictions.py).  The CI assertion holds for --boot 1000 only.

  python code/bootstrap_diagnostic.py
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-6
GRID = np.linspace(0, 1, 101)


def exact_area(recall, precision):
    env = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * env))


def run_seed(root, seed, B):
    sys.path.insert(0, str(Path(root) / "code"))
    from adaptexit.common import arrays, jload, load_cache, load_select, mode_route, resolve
    from adaptexit.metrics import Evaluator, ci95
    from stats import PAIRS
    from ultralytics.utils.metrics import compute_ap

    args = resolve(argparse.Namespace(seeds=[seed], weights_root=str(Path(root) / "runs"),
                                      out=str(Path(root) / "results")))
    cache = load_cache(args, seed, "test", "")
    arr, sel = arrays(cache), load_select(args, seed)
    ev = Evaluator(cache["recs"])
    ref = jload(Path(root) / "results" / f"stats_seed{seed}.json")
    gt, n = ev.gt_per_img, ev.n
    counts = [np.bincount(np.random.default_rng(b).integers(0, n, n), minlength=n) for b in range(B)]

    names = sorted({m for p in PAIRS for m in p})
    ap101, area, rmax, pend, point = {}, {}, {}, {}, {}
    for m in names:
        route = mode_route(m, arr, sel)
        assert route is not None, (seed, m)
        tp, conf, img = ev.system(route)
        order = np.argsort(-conf, kind="stable")
        t, img = tp[order, 0], img[order]
        ap101[m], area[m], rmax[m], pend[m] = (np.zeros(B) for _ in range(4))
        for b, cnt in enumerate(counts):
            w = cnt[img].astype(np.float64)
            nz = w > 0
            wv, tv = w[nz], t[nz]
            ngw = float((cnt * gt).sum())
            ctp = np.cumsum(wv * tv)
            cfp = np.cumsum(wv * (~tv))
            r = ctp / max(ngw, 1e-9)
            p = ctp / np.maximum(ctp + cfp, 1e-9)
            ap101[m][b] = compute_ap(r, p)[0]
            area[m][b] = exact_area(r, p)
            rmax[m][b], pend[m][b] = r[-1], p[-1]
        # point estimates: 101-point via ap_per_class (as stats.py), exact area on the full test set
        ctp, cfp = np.cumsum(t), np.cumsum(~t)
        point[m] = (ev.map(route)[0], exact_area(ctp / ev.n_gt, ctp / (ctp + cfp)))
        print(f"seed {seed}: {m} done", flush=True)

    rows = {}
    for A, Bm in PAIRS:
        key = f"{A}-{Bm}"
        d = (ap101[A] - ap101[Bm]) * 100
        de = (area[A] - area[Bm]) * 100
        lo, hi = (x * 100 for x in ci95(ap101[A] - ap101[Bm]))
        ref_m = ref["map"][key]
        pt = (point[A][0] - point[Bm][0]) * 100
        assert abs(lo - ref_m["ci95_lo_pts"]) < TOL and abs(hi - ref_m["ci95_hi_pts"]) < TOL, (
            seed, key, lo, hi, ref_m["ci95_lo_pts"], ref_m["ci95_hi_pts"])
        assert abs(pt - ref_m["mAP50_diff_pts"]) < TOL, (seed, key, pt, ref_m["mAP50_diff_pts"])
        elo, ehi = ci95(de)
        cross = np.searchsorted(GRID, rmax[A], side="right") != np.searchsorted(GRID, rmax[Bm], side="right")
        rows[key] = {
            "diff101_pts": pt, "ci101_lo_pts": lo, "ci101_hi_pts": hi,
            "diff_exact_pts": (point[A][1] - point[Bm][1]) * 100, "ci_exact_lo_pts": elo, "ci_exact_hi_pts": ehi,
            "cross_frac": float(cross.mean()),
            "mean_diff101_cross_pts": float(d[cross].mean()) if cross.any() else None,
            "mean_diff101_nocross_pts": float(d[~cross].mean()) if (~cross).any() else None,
            "maxrecall_A": float(rmax[A].mean()), "maxrecall_B": float(rmax[Bm].mean()),
            "endprecision_A": float(pend[A].mean()), "endprecision_B": float(pend[Bm].mean()),
        }
    return str(seed), rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="directory holding code/, runs/, results/")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"), help="output directory")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 1024])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=5, help="seeds processed in parallel")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        res = dict(ex.map(run_seed, [a.root] * len(a.seeds), a.seeds, [a.boot] * len(a.seeds)))

    sys.path.insert(0, str(Path(a.root) / "code"))
    from adaptexit.common import jdump
    jdump({"B": a.boot, "n_pairs_reproduced": sum(len(v) for v in res.values()), "tolerance_pts": TOL,
           "seeds": res}, out / "bootstrap_diagnostic.json")
    with open(out / "bootstrap_diagnostic.csv", "w", newline="", encoding="utf-8") as f:
        first = next(iter(res.values()))
        w = csv.DictWriter(f, ["seed", "pair"] + list(next(iter(first.values()))))
        w.writeheader()
        for s, rows in res.items():
            for k, v in rows.items():
                w.writerow({"seed": s, "pair": k, **v})
    print("ALL ASSERTIONS PASSED", flush=True)


if __name__ == "__main__":
    main()
