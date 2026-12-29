"""E6 / E6b / E6c / E7: scale-stratified accuracy, anchor-scale provenance, density/difficulty strata, zero-fill analysis.

  python analysis_scale.py --seeds 42 123 456 789 1024 --split test
Output: results/analysis_scale_<run>_<split>.json

E6   AP_S/AP_M/AP_L (pycocotools; 640-letterbox areas <32^2, 32^2-96^2, >96^2) for Full / P4 / P3, GT share per size
E6b  share of Full-path post-NMS detections coming from P3 / P4 / P5 anchors (all detections and conf >= 0.25)
E6c  Full-vs-P4 mAP difference per quartile of (i) GT count per image, (ii) per-image AP@0.5 of the Full path
     (difficulty proxy; note: conditioning on Full's own AP biases the Full-P4 gap upward by regression to the mean)
     and the number of images on which P4 has higher / equal / lower AP@0.5 than Full
E7   zero-fill analysis of the P4 path (P5 branch fed with zeros): max P5-anchor score, #P5 boxes >= 0.001, how many
     survive NMS, equality of P4 with the 'P3+P4 anchors only' decoding, #boxes where P4 and Full differ, raw output
     identity of the P3/P4 anchor blocks (independent branches => differences come only from the P5 anchor block).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptexit.common import (add_common_args, jdump, load_cache, out_file, resolve, run_name, splits_of,  # noqa: E402
                              tag_of)
from adaptexit.metrics import Evaluator, coco_size_ap, per_image_ap50  # noqa: E402


def quart_table(ev_full_sys, ev, bins, label):
    rows = []
    for q in sorted(bins.unique()):
        idx = np.where(bins.to_numpy() == q)[0]
        e = Evaluator(ev["recs"], idx=idx)
        f50, f5095, _, _ = e.map(key="Full")
        p50, p5095, _, _ = e.map(key="P4")
        rows.append({label: int(q) + 1, "n_images": int(len(idx)), "n_gt": int(e.n_gt),
                     "mean_gt_per_img": float(e.n_gt / max(len(idx), 1)), "mAP50_Full": f50, "mAP50_P4": p50,
                     "diff_P4_minus_Full_pts": (p50 - f50) * 100, "mAP5095_Full": f5095, "mAP5095_P4": p5095})
    return rows


def analyse(args, seed, split):
    tag = tag_of(limit=args.limit)
    out = out_file(args, "analysis_scale", seed, split, tag, "json")
    if out.exists() and not args.force:
        print(f"[scale] {out} exists -- skip")
        return
    recs = load_cache(args, seed, split, tag)["recs"]
    n = len(recs)
    res = {"seed": str(seed), "split": split, "n_images": n}
    # ---------------- E6
    if not args.skip_coco:
        sz = {k: coco_size_ap(recs, key=k) for k in ("Full", "P4", "P3")}
        res["E6_size_ap"] = {k: {a: v[a] for a in ("all", "S", "M", "L")} for k, v in sz.items()}
        gc = sz["Full"]["gt_counts"]
        tot = max(sum(gc.values()), 1)
        res["E6_gt_counts"] = {**gc, "fractions": {k: v / tot for k, v in gc.items()}}
    # ---------------- E6b
    sc = np.concatenate([r["Full"]["scale"] for r in recs])
    cf = np.concatenate([r["Full"]["dets"][:, 4] for r in recs])
    def shares(mask):
        m = max(int(mask.sum()), 1)
        return {"P3": float(((sc == 0) & mask).sum() / m), "P4": float(((sc == 1) & mask).sum() / m),
                "P5": float(((sc == 2) & mask).sum() / m), "n_dets": int(mask.sum())}
    res["E6b_source_scale_of_Full_dets"] = {"all_conf>=0.001": shares(np.ones_like(cf, bool)),
                                            "conf>=0.25": shares(cf >= 0.25)}
    # ---------------- E6c
    ev = Evaluator(recs)
    f50, f5095, _, _ = ev.map(key="Full")
    p50, p5095, _, _ = ev.map(key="P4")
    res["mAP"] = {"Full": {"mAP50": f50, "mAP50-95": f5095}, "P4": {"mAP50": p50, "mAP50-95": p5095},
                  "P3": dict(zip(("mAP50", "mAP50-95"), ev.map(key="P3")[:2]))}
    ngt = pd.Series([len(r["gt"]) for r in recs])
    ap_full = np.array([per_image_ap50(r, "Full") for r in recs])
    ap_p4 = np.array([per_image_ap50(r, "P4") for r in recs])
    ap_p3 = np.array([per_image_ap50(r, "P3") for r in recs])
    ctx = {"recs": recs}
    res["E6c_by_gt_count_quartile"] = quart_table(None, ctx, pd.qcut(ngt.rank(method="first"), 4, labels=False), "quartile")
    valid = ~np.isnan(ap_full)
    q_ap = pd.Series(np.where(valid, ap_full, np.nan))
    bins = pd.qcut(q_ap.rank(method="first"), 4, labels=False).fillna(0)
    res["E6c_by_full_ap_quartile"] = quart_table(None, ctx, bins.astype(int), "quartile")
    d = (ap_p4 - ap_full)[valid]
    eps = 1e-9
    res["E6c_P4_vs_Full_per_image_AP50"] = {
        "n_images_with_gt": int(valid.sum()), "P4_higher": int((d > eps).sum()), "equal": int((np.abs(d) <= eps).sum()),
        "P4_lower": int((d < -eps).sum()), "mean_delta": float(d.mean()), "max_gain": float(d.max()),
        "max_loss": float(d.min()), "frac_P4_higher": float((d > eps).mean()),
        "P3_vs_Full_P3_higher": int(((ap_p3 - ap_full)[valid] > eps).sum())}
    # ---------------- E7
    zp = pd.DataFrame([r["zp"] for r in recs])
    q = lambda s: {"min": float(s.min()), "median": float(s.median()), "mean": float(s.mean()),  # noqa: E731
                   "p95": float(s.quantile(0.95)), "max": float(s.max())}
    res["E7_zero_fill"] = {
        "P5_branch_input": "zeros (never seen during detector training)",
        "p5_max_score_P4mode": q(zp.p5_max_score_P4mode),
        "p5_n_boxes_ge_0.001_P4mode": q(zp.p5_n_ge_conf_P4mode.astype(float)),
        "images_with_any_p5_box_ge_0.001": int((zp.p5_n_ge_conf_P4mode > 0).sum()),
        "p5_boxes_surviving_nms_P4mode": {"total": int(zp.p5_n_survive_nms_P4mode.sum()),
                                           "images_with_any": int((zp.p5_n_survive_nms_P4mode > 0).sum())},
        "P4_identical_to_P3P4_anchor_only_decoding": {"images_identical": int(zp.P4_equals_P34only.sum()),
                                                      "n_images": int(len(zp))},
        "raw_P3P4_anchor_block_maxabsdiff_P4_vs_Full": float(zp.raw_P34_maxabsdiff_P4_vs_Full.max()),
        "raw_P3_anchor_block_maxabsdiff_P3mode_vs_Full": float(zp.raw_P3_maxabsdiff_P3mode_vs_Full.max()),
        "p5_max_score_Full": q(zp.p5_max_score_Full),
        "p5_n_boxes_ge_0.001_Full": q(zp.p5_n_ge_conf_Full.astype(float)),
        "boxes_P4_not_in_Full": {"total": int(zp.n_P4_dets_not_in_Full.sum()),
                                 "images_with_any": int((zp.n_P4_dets_not_in_Full > 0).sum()),
                                 "mean_per_image": float(zp.n_P4_dets_not_in_Full.mean())},
        "boxes_Full_not_in_P4": {"total": int(zp.n_Full_dets_not_in_P4.sum()),
                                 "images_with_any": int((zp.n_Full_dets_not_in_P4 > 0).sum()),
                                 "mean_per_image": float(zp.n_Full_dets_not_in_P4.mean())},
        "mean_boxes_per_image": {"P4": float(zp.n_P4.mean()), "Full": float(zp.n_Full.mean())},
    }
    jdump(res, out)
    f = res["E7_zero_fill"]
    print(f"[scale] {run_name(seed)} {split}: Full {f50:.4f} P4 {p50:.4f}; P4 higher on "
          f"{res['E6c_P4_vs_Full_per_image_AP50']['P4_higher']}/{int(valid.sum())} images; "
          f"P5 box survivors {f['p5_boxes_surviving_nms_P4mode']['total']}; "
          f"P4==P34only on {f['P4_identical_to_P3P4_anchor_only_decoding']['images_identical']}/{n}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, split="test")
    ap.add_argument("--skip-coco", action="store_true")
    a = resolve(ap.parse_args())
    for seed in a.seeds:
        for split in splits_of(a):
            analyse(a, seed, split)


if __name__ == "__main__":
    main()
