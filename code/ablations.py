"""E11: ablations on the full 588-image validation split, all seeds.

  python ablations.py --seeds 42 123 456 789 1024
Design
  * exit position : Full, P3 only, P4 only, Adaptive P3+P4 (default configuration)
  * head capacity : hidden width 32 / 64 / 128 (default) / 256 / linear (GAP -> Linear(C,1))
  * agreement wts : (conf,count,IoU) = 0.4/0.3/0.3 (default), 1/0/0, 0/1/0, 0/0/1, .5/.5/0, .5/0/.5, 0/.5/.5, 1/3 each
  The three tables share the SAME default-configuration row (computed once per seed).
  Heads of every configuration are re-trained with exactly the calibrate.py procedure from the seed's calibration cache
  (512 training images; pooled F3/F4 vectors + detections cached in runs/<run>/calib_cache.pkl) and applied to the
  cached validation features.
Selection / reporting protocol (avoids "selection-optimistic" numbers): the 588 validation images are split ONCE with a
  fixed RNG (random.Random(20241208)) into a SELECT half (294 images, thresholds chosen with the standard rule:
  mAP@0.5 drop <= 1.0 pt vs Full on that half, early-exit share 5-95 %, minimum latency, fine grid) and a REPORT half
  (294 images, all numbers in the tables).  The split (image names) is stored in results/ablation_val_split.json.
Latency = per-stage mean latency measured on the validation split (time_inference.py --stages), combined with the
  routing shares ("synthesised from mean stage latencies"); if no stage file exists a 50-image quick measurement is used.
Output: results/ablation_seed{S}.json
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptexit.common import (FINE_T3, FINE_T4, add_common_args, arrays, jdump, load_cache, load_stage_latency,  # noqa: E402
                              resolve, route_from_scores, run_dir, run_name, stage_share, tag_of)
from adaptexit.headtrain import (CONFIGS, HEAD_CONFIGS, WEIGHT_CONFIGS, build_calib_cache, score,  # noqa: E402
                                 train_heads)
from adaptexit.metrics import Evaluator  # noqa: E402
from adaptexit.truncated import load_truncated  # noqa: E402
from select_thresholds import eval_grid, pick  # noqa: E402

SPLIT_SEED = 20241208


def do_seed(args, seed):
    tag = tag_of(limit=args.limit)
    out = args.out / f"ablation_{run_name(seed)}.json"
    if out.exists() and not args.force:
        print(f"[ablation] {out} exists -- skip")
        return
    rd = run_dir(args, seed)
    cache = load_cache(args, seed, "val", tag)
    recs = cache["recs"]
    arr = arrays(cache)
    n = len(recs)
    perm = list(range(n))
    random.Random(SPLIT_SEED).shuffle(perm)
    sel_idx, rep_idx = np.array(sorted(perm[: n // 2])), np.array(sorted(perm[n // 2:]))
    split_file = args.out / "ablation_val_split.json"
    if not split_file.exists() or args.force:
        jdump({"rng_seed": SPLIT_SEED, "n_val": n, "select": [arr["names"][i] for i in sel_idx],
               "report": [arr["names"][i] for i in rep_idx]}, split_file)
    ev_sel, ev_rep = Evaluator(recs, idx=sel_idx), Evaluator(recs, idx=rep_idx)
    lat = load_stage_latency(args, seed, "val", arr["names"], tag).mean()
    lat_agree = lat.route_latency("agreement")
    lat_fixed = lat.route_latency("fixed")
    sval = int(seed) if str(seed).isdigit() else 0

    tm = load_truncated(rd / "weights" / "best.pt", "cuda")
    cc = build_calib_cache(rd, tm)
    del tm
    v3 = np.stack([r["v3"] for r in recs])
    v4 = np.stack([r["v4"] for r in recs])
    full_sel = ev_sel.map(key="Full")[0]
    res = {"seed": str(seed), "protocol": "validation: thresholds selected on SELECT half, numbers on REPORT half",
           "n_select": int(len(sel_idx)), "n_report": int(len(rep_idx)), "latency_source": lat.source,
           "full_val_report_half": {"mAP50": ev_rep.map(key="Full")[0], "mAP50-95": ev_rep.map(key="Full")[1]},
           "fixed": {}, "configs": {}}
    for k, ridx in (("P3", 0), ("P4", 1), ("Full", 2)):
        m50, m5095, _, _ = ev_rep.map(key=k)
        res["fixed"][k] = {"mAP50": m50, "mAP50-95": m5095, "latency_ms": float(lat_fixed[ridx, 0]),
                           "share": {"P3": float(k == "P3"), "P4": float(k == "P4"), "Full": float(k == "Full")}}
    cfgs = list(dict.fromkeys(["default"] + HEAD_CONFIGS + WEIGHT_CONFIGS))
    for cfg in cfgs:
        hidden, w = CONFIGS[cfg]
        heads, info = train_heads(cc, hidden, w, sval)
        s3, s4 = score(heads["P3"], v3), score(heads["P4"], v4)
        grid = eval_grid(ev_sel, s3[sel_idx], s4[sel_idx], lat_agree[:, sel_idx], FINE_T3, FINE_T4, "fine", full_sel, {})
        row, fb = pick(grid)
        t3, t4 = float(row.tau_p3), float(row.tau_p4)
        route = route_from_scores(s3[rep_idx], s4[rep_idx], t3, t4)
        m50, m5095, _, _ = ev_rep.map(route)
        lat_rep = float(lat_agree[route, 0].mean())  # mean-stage latency of each route (images share the same means)
        ent = {"hidden": hidden, "weights": list(w), "tau_p3": t3, "tau_p4": t4, "fallback_no_feasible_point": bool(fb),
               "n_feasible_select": int(grid.feasible.sum()), "mAP50": m50, "mAP50-95": m5095,
               "share": stage_share(route), "latency_ms": lat_rep, "score_mean_P3": float(s3.mean()),
               "score_mean_P4": float(s4.mean()), **info}
        if cfg == "default":
            ent["max_abs_diff_scores_vs_heads_pt"] = float(max(np.abs(s3 - arr["s3"]).max(), np.abs(s4 - arr["s4"]).max()))
        res["configs"][cfg] = ent
        print(f"[ablation] {run_name(seed)} {cfg:10s} tau=({t3:.3f},{t4:.3f}) mAP50={m50:.4f} "
              f"shares P3/P4/Full={ent['share']['P3']:.2f}/{ent['share']['P4']:.2f}/{ent['share']['Full']:.2f} "
              f"lat={lat_rep:.2f}ms{' FALLBACK' if fb else ''}", flush=True)
    jdump(res, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, split=None)
    a = resolve(ap.parse_args())
    for seed in a.seeds:
        do_seed(a, seed)


if __name__ == "__main__":
    main()
