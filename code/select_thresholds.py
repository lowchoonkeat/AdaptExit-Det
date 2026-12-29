"""E4 / E5: validation-based threshold selection for the agreement controller and the post-NMS baseline.

Rule (fixed in advance, identical to the paper): among grid points whose validation mAP@0.5 is at most 1.0 point
below the Full path and whose early-exit share (P3 + P4 exits) lies in [5 %, 95 %], pick the one with the lowest
synthesised validation latency (ties -> larger tau_p3, then larger tau_p4).  Validation latency of a route is
synthesised from the per-image stage latencies measured on the validation split (time_inference.py --stages);
if no such file exists a quick 50-image mean-stage measurement is used and flagged in `latency_source`.

Grids (fixed here before any result is seen)
  agreement  transferred : coarse 4x4  tau_P3 {0.88,0.90,0.92,0.94} x tau_P4 {0.97,0.98,0.99,0.995}  (transfer seed only;
                           the selected pair is then used unchanged for all seeds)
  agreement  own-seed    : fine 14x10 tau_P3 0.85..0.98 step 0.01 x tau_P4 0.950..0.995 step 0.005  (every seed independently)
  post-NMS   own-seed    : 20x20 grid, linspace between the 5 % and 95 % quantiles of that seed's validation scores
                           (mean post-NMS confidence of the P3 path / of the P4 path)
  post-NMS   transferred : the transfer seed's 20x20 grid and selected pair, used unchanged for all seeds.

Outputs: results/val_grid_agreement_seed{S}.csv, results/val_grid_postnms_seed{S}.csv, results/select_seed{S}.json
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptexit.common import (COARSE_T3, COARSE_T4, EXIT_MAX, EXIT_MIN, FINE_T3, FINE_T4, MAX_DROP_PTS,  # noqa: E402
                              add_common_args, arrays, jdump, load_cache, load_stage_latency, out_file,
                              resolve, route_from_scores, run_name, stage_share, tag_of)
from adaptexit.metrics import Evaluator  # noqa: E402


def eval_grid(ev, sc3, sc4, lat_mat, t3s, t4s, grid, full_m50, memo):
    rows = []
    ar = np.arange(len(sc3))
    for t3 in t3s:
        for t4 in t4s:
            route = route_from_scores(sc3, sc4, t3, t4)
            k = route.tobytes()
            if k not in memo:
                memo[k] = ev.map(route)
            m50, m5095, P, R = memo[k]
            sh = stage_share(route)
            early = 1.0 - sh["Full"]
            drop = (full_m50 - m50) * 100
            rows.append({"grid": grid, "tau_p3": t3, "tau_p4": t4, "share_P3": sh["P3"], "share_P4": sh["P4"],
                         "share_Full": sh["Full"], "early_exit": early, "map50": m50, "map5095": m5095,
                         "delta_map50_pts": -drop, "latency_ms": float(lat_mat[route, ar].mean()),
                         "feasible": bool(drop <= MAX_DROP_PTS + 1e-12 and EXIT_MIN <= early <= EXIT_MAX)})
    return pd.DataFrame(rows)


def pick(df):
    """-> (row, fallback flag)."""
    feas = df[df.feasible]
    fb = feas.empty
    pool = df.assign(_drop=-df.delta_map50_pts) if fb else feas
    if fb:
        pool = pool[pool._drop == pool._drop.min()]
    pool = pool.sort_values(["latency_ms", "tau_p3", "tau_p4"], ascending=[True, False, False])
    return pool.iloc[0], fb


def entry(row, fb, nfeas, source_seed=None, grid_note=None):
    e = {"tau_p3": float(row.tau_p3), "tau_p4": float(row.tau_p4), "grid": row.grid,
         "map50": float(row.map50), "map5095": float(row.map5095), "delta_map50_pts": float(row.delta_map50_pts),
         "share": {"P3": float(row.share_P3), "P4": float(row.share_P4), "Full": float(row.share_Full)},
         "early_exit": float(row.early_exit), "latency_ms": float(row.latency_ms), "feasible_count": int(nfeas),
         "fallback_no_feasible_point": bool(fb), "source_seed": source_seed}
    if fb:
        print(f"  WARNING: no feasible grid point ({grid_note}); fallback = smallest mAP drop")
    return e


def point_row(ev, sc3, sc4, lat_mat, t3, t4, grid, full_m50):
    return eval_grid(ev, sc3, sc4, lat_mat, [t3], [t4], grid, full_m50, {}).iloc[0]


def quant_grid(c3, c4, n=20):
    return (np.round(np.linspace(np.quantile(c3, 0.05), np.quantile(c3, 0.95), n), 5),
            np.round(np.linspace(np.quantile(c4, 0.05), np.quantile(c4, 0.95), n), 5))


def process(args, seed, split="val"):
    tag = tag_of(limit=args.limit)
    cache = load_cache(args, seed, split, tag)
    recs = cache["recs"]
    arr = arrays(cache)
    ev = Evaluator(recs)
    full_m50, full_m5095, _, _ = ev.map(key="Full")
    lat = load_stage_latency(args, seed, split, arr["names"], tag)
    out = {"seed": str(seed), "split": split, "n_images": len(recs), "latency_source": lat.source,
           "full": {"map50": full_m50, "map5095": full_m5095},
           "rule": {"max_drop_pts": MAX_DROP_PTS, "early_exit_range": [EXIT_MIN, EXIT_MAX]}}
    print(f"[select] {run_name(seed)}: val Full mAP50={full_m50:.4f}; latency source: {lat.source}")
    # ---------------- agreement controller
    lm = lat.route_latency("agreement")
    memo = {}
    coarse = eval_grid(ev, arr["s3"], arr["s4"], lm, COARSE_T3, COARSE_T4, "coarse", full_m50, memo)
    fine = eval_grid(ev, arr["s3"], arr["s4"], lm, FINE_T3, FINE_T4, "fine", full_m50, memo)
    out["_coarse"] = coarse
    own_row, fb = pick(fine)
    out["agreement"] = {"own": entry(own_row, fb, fine.feasible.sum(), run_name(seed), "agreement own")}
    pd.concat([coarse, fine]).to_csv(out_file(args, "val_grid_agreement", seed), index=False)
    # ---------------- post-NMS baseline
    lm_p = lat.route_latency("postnms")
    g3, g4 = quant_grid(arr["c3"], arr["c4"])
    own_grid = eval_grid(ev, arr["c3"], arr["c4"], lm_p, g3, g4, "own20x20", full_m50, {})
    row, fb = pick(own_grid)
    out["postnms"] = {"own": entry(row, fb, own_grid.feasible.sum(), run_name(seed), "postnms own")}
    out["_postnms_grid"] = (g3, g4)
    out["_postnms_df"] = own_grid
    out["_arr"] = (ev, arr, lat)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, split=None)
    ap.add_argument("--transfer-seed", default=None, help="seed whose selection is transferred (default 42, else first)")
    a = resolve(ap.parse_args())
    ts = a.transfer_seed if a.transfer_seed is not None else ("42" if "42" in [str(s) for s in a.seeds] or 42 in a.seeds
                                                             else str(a.seeds[0]))
    ts = int(ts) if str(ts).isdigit() else ts
    order = [ts] + [s for s in a.seeds if s != ts]
    results = {}
    for seed in order:
        results[seed] = process(a, seed)
    src = results[ts]
    # transferred = coarse-grid selection on the transfer seed; post-NMS transferred = transfer seed's own 20x20 selection
    crow, cfb = pick(src["_coarse"])
    t_agree = (float(crow.tau_p3), float(crow.tau_p4))
    t_post = (src["postnms"]["own"]["tau_p3"], src["postnms"]["own"]["tau_p4"])
    print(f"[select] transferred agreement thresholds from {run_name(ts)}: {t_agree} "
          f"(feasible coarse points: {int(src['_coarse'].feasible.sum())}{'; FALLBACK' if cfb else ''})")
    print(f"[select] transferred post-NMS thresholds from {run_name(ts)}: {t_post}")
    for seed in a.seeds:
        r = results[seed]
        ev, arr, lat = r["_arr"]
        full_m50 = r["full"]["map50"]
        lm = lat.route_latency("agreement")
        row = point_row(ev, arr["s3"], arr["s4"], lm, *t_agree, "transferred", full_m50)
        e = entry(row, cfb if seed == ts else False, src["_coarse"].feasible.sum() if seed == ts else -1, run_name(ts))
        e["feasible_on_this_seed_val"] = bool(row.feasible)
        r["agreement"]["transferred"] = e
        lmp = lat.route_latency("postnms")
        row = point_row(ev, arr["c3"], arr["c4"], lmp, *t_post, "transferred", full_m50)
        e = entry(row, False, -1, run_name(ts))
        e["feasible_on_this_seed_val"] = bool(row.feasible)
        r["postnms"]["transferred"] = e
        # transfer-seed 20x20 grid evaluated on this seed (for the full val-grid CSV); own grid already evaluated
        tg = eval_grid(ev, arr["c3"], arr["c4"], lmp, *src["_postnms_grid"], "transfer_seed_grid", full_m50, {}) \
            if seed != ts else None
        pd.concat([r["_postnms_df"]] + ([tg] if tg is not None else [])).to_csv(
            out_file(a, "val_grid_postnms", seed), index=False)
        res = {k: v for k, v in r.items() if not k.startswith("_")}
        jdump(res, out_file(a, "select", seed, ext="json"))
        ag, po = res["agreement"], res["postnms"]
        print(f"[select] {run_name(seed)}  agreement own {ag['own']['tau_p3']}/{ag['own']['tau_p4']} "
              f"shares {ag['own']['share']}  | transferred {ag['transferred']['tau_p3']}/{ag['transferred']['tau_p4']} "
              f"shares {ag['transferred']['share']}")
        print(f"          postnms   own {po['own']['tau_p3']:.4f}/{po['own']['tau_p4']:.4f}  "
              f"transferred {po['transferred']['tau_p3']:.4f}/{po['transferred']['tau_p4']:.4f}")


if __name__ == "__main__":
    main()
