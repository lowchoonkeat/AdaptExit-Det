"""E13: paired statistics.

Within each seed (test split):
  * latency   : per-image paired difference of the per-image median latencies (mean, 95 % bootstrap CI over images
                with 1000 resamples, paired t-test, Wilcoxon signed-rank);
  * accuracy  : difference in mAP@0.5 (and mAP@0.5:0.95 with --boot-5095) with an image-level bootstrap 95 % CI
                (1000 resamples, identical resampled images for both systems of a pair).
Across seeds (n = number of seeds, df = n-1): paired t-test on the per-seed mean differences and 95 % t-interval.
The cross-seed test is the primary evidence; the pooled per-image test is only descriptive (seeds are not
independent samples of images).

Comparison pairs (A - B): P3-Full, P4-Full, Adaptive_trans-P4, Adaptive_own-P4, PostNMS_trans-P4, PostNMS_own-P4,
                          Adaptive_own-PostNMS_own.
Outputs: results/stats_seed{S}.json, results/stats_crossseed.json
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptexit.common import (add_common_args, arrays, jdump, load_cache, load_select, mode_route, out_file,  # noqa: E402
                              resolve, run_name, tag_of)
from adaptexit.metrics import Evaluator, bootstrap_ap, ci95  # noqa: E402

PAIRS = [("P3", "Full"), ("P4", "Full"), ("Adaptive_trans", "P4"), ("Adaptive_own", "P4"),
         ("PostNMS_trans", "P4"), ("PostNMS_own", "P4"), ("Adaptive_own", "PostNMS_own")]


def boot_mean_ci(d, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(d)
    m = d[rng.integers(0, n, (B, n))].mean(1)
    return ci95(m)


def latency_pair(a, b, boot):
    d = np.asarray(a) - np.asarray(b)
    lo, hi = boot_mean_ci(d, boot)
    t = st.ttest_rel(a, b)
    try:
        w = st.wilcoxon(d) if np.any(d != 0) else None
    except ValueError:
        w = None
    return {"mean_diff_ms": float(d.mean()), "ci95_lo": lo, "ci95_hi": hi, "t": float(t.statistic),
            "p_t": float(t.pvalue), "wilcoxon_p": None if w is None else float(w.pvalue), "n": int(len(d)),
            "frac_a_faster": float((d < 0).mean())}


def per_seed(args, seed, tag):
    cache = load_cache(args, seed, "test", tag)
    arr = arrays(cache)
    sel = load_select(args, seed)
    tp = out_file(args, "timing", seed, "test", tag)
    tim = pd.read_csv(tp) if tp.exists() else None
    ev = Evaluator(cache["recs"])
    routes = {m: mode_route(m, arr, sel) for m in ("Full", "P3", "P4", "Adaptive_trans", "Adaptive_own",
                                                  "PostNMS_trans", "PostNMS_own")}
    routes = {m: r for m, r in routes.items() if r is not None}
    cols = (0, "all") if args.boot_5095 else (0,)
    res = {"seed": str(seed), "n_images": len(arr["names"]), "latency": {}, "map": {}, "modes": {}}
    sysm, boots, point = {}, {}, {}
    for m, r in routes.items():
        sysm[m] = ev.system(r)
        m50, m5095, _, _ = ev.map(r)
        point[m] = (m50, m5095)
        boots[m] = bootstrap_ap(sysm[m], ev.gt_per_img, args.boot, seed=0, cols=cols)
        res["modes"][m] = {"mAP50": m50, "mAP50-95": m5095,
                           "mAP50_ci95": list(ci95(boots[m][:, 0]))}
        if tim is not None and m in tim:
            res["modes"][m]["latency_ms_mean"] = float(tim[m].mean())
            res["modes"][m]["latency_ms_sd_images"] = float(tim[m].std(ddof=1))
    for A, B in PAIRS:
        key = f"{A}-{B}"
        if A in routes and B in routes:
            diff = boots[A] - boots[B]
            res["map"][key] = {"mAP50_diff_pts": (point[A][0] - point[B][0]) * 100,
                               "ci95_lo_pts": ci95(diff[:, 0])[0] * 100, "ci95_hi_pts": ci95(diff[:, 0])[1] * 100,
                               "mAP50-95_diff_pts": (point[A][1] - point[B][1]) * 100}
            if args.boot_5095:
                res["map"][key]["mAP50-95_boot_ci95_pts"] = [x * 100 for x in ci95(diff[:, 1])]
        if tim is not None and A in tim and B in tim:
            res["latency"][key] = latency_pair(tim[A].to_numpy(), tim[B].to_numpy(), args.boot)
    jdump(res, out_file(args, "stats", seed, ext="json"))
    print(f"[stats] {run_name(seed)}: " + ", ".join(
        f"{k}: {v['mean_diff_ms']:+.2f} ms" for k, v in res["latency"].items()))
    return res


def cross_seed(args, per, tag):
    def tstat(x):
        x = np.asarray(x, float)
        n = len(x)
        if n < 2:
            return {"n_seeds": n, "mean": float(x.mean()) if n else None, "sd": None, "t": None, "p": None,
                    "ci95": None, "df": n - 1}
        sd = x.std(ddof=1)
        se = sd / np.sqrt(n)
        tcrit = st.t.ppf(0.975, n - 1)
        t = x.mean() / se if se > 0 else float("inf")
        return {"n_seeds": n, "df": n - 1, "mean": float(x.mean()), "sd": float(sd), "t": float(t),
                "p": float(2 * st.t.sf(abs(t), n - 1)), "ci95": [float(x.mean() - tcrit * se), float(x.mean() + tcrit * se)]}

    out = {"seeds": [r["seed"] for r in per], "latency_ms": {}, "mAP50_pts": {}, "pooled_descriptive_latency": {}}
    for A, B in PAIRS:
        key = f"{A}-{B}"
        lat = [r["latency"][key]["mean_diff_ms"] for r in per if key in r["latency"]]
        if lat:
            out["latency_ms"][key] = {**tstat(lat), "per_seed": lat}
        mp = [r["map"][key]["mAP50_diff_pts"] for r in per if key in r["map"]]
        if mp:
            out["mAP50_pts"][key] = {**tstat(mp), "per_seed": mp}
        d_all = []
        for r in per:
            tp = out_file(args, "timing", r["seed"] if not str(r["seed"]).isdigit() else int(r["seed"]), "test", tag)
            if tp.exists():
                t = pd.read_csv(tp)
                if A in t and B in t:
                    d_all.append(t[A].to_numpy() - t[B].to_numpy())
        if d_all:
            d = np.concatenate(d_all)
            out["pooled_descriptive_latency"][key] = {"n_images_total": int(len(d)), "mean_diff_ms": float(d.mean()),
                                                      "p_t": float(st.ttest_1samp(d, 0).pvalue)}
    jdump(out, args.out / "stats_crossseed.json")
    print("[stats] cross-seed:", {k: (round(v["mean"], 3), v["p"]) for k, v in out["latency_ms"].items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, split=None)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--boot-5095", action="store_true", help="also bootstrap mAP@0.5:0.95 (10x slower)")
    a = resolve(ap.parse_args())
    tag = tag_of(limit=a.limit)
    per = [per_seed(a, s, tag) for s in a.seeds]
    cross_seed(a, per, tag)


if __name__ == "__main__":
    main()
