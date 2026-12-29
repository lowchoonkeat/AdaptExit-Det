"""E3: cache per-image predictions of the P3 / P4 / Full paths (post-NMS, conf 0.001, IoU 0.7, max_det 1000).

  python cache_predictions.py --seeds 42 123 456 789 1024 --split both
  python cache_predictions.py --seeds smoke --split val --limit 20          # smoke test

Per image the cache holds
  gt (letterboxed xyxy), ratio/pad/orig_shape,
  P3 / P4 / Full  : {'dets': (n,6) xyxy,conf,cls  sorted by conf, 'scale': (n,) source anchor scale 0/1/2 = P3/P4/P5},
  P4_300 / Full_300: same with max_det=300 (sensitivity analysis; NMS actually re-run with max_det=300),
  tp[key]         : (n,10) TP matrix of each key against the GT (Ultralytics matching),
  s_P3, s_P4      : confidence-head scores, v3 / v4 : pooled F3 / F4 vectors (so heads can be re-trained offline),
  cbar[P3/P4/Full]: mean post-NMS detection confidence (0 if empty),
  zp              : zero-padding diagnostics (E7).
Output: <weights-root>/<run>/cache_<split><suffix>.pkl  and  results/cache_summary_<run>_<split><suffix>.json.
Options --imgsz / --fp16 produce the E9 (a)/(b) caches (suffix _img512 / _fp16).
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptexit.common import (add_common_args, cache_path, jdump, out_file, resolve, run_dir, run_name,  # noqa: E402
                              splits_of, tag_of)
from adaptexit.data import load_gt, load_image, read_list  # noqa: E402
from adaptexit.heads import build_heads  # noqa: E402
from adaptexit.metrics import Evaluator, tp_for  # noqa: E402
from adaptexit.truncated import PATHS, anchor_ranges, load_truncated  # noqa: E402

CONF, IOU, MAX_DET = 0.001, 0.7, 1000


def _pack(res):
    d = res["dets"].detach().cpu().numpy().astype(np.float32)
    s = res["scale"].detach().cpu().numpy().astype(np.int8)
    o = np.argsort(-d[:, 4], kind="stable") if len(d) else np.zeros(0, int)
    return {"dets": d[o], "scale": s[o]}


def zero_pad_diag(tm, ys, post, hw):
    """E7 diagnostics from raw outputs (1, 5, A) and post-NMS results."""
    rngs = anchor_ranges(*hw)
    a34 = rngs[1][1]
    y4, yf = ys["P4"], ys["Full"]
    p5_p4 = y4[0, 4:, a34:]
    p5_f = yf[0, 4:, a34:]
    only34 = tm.postprocess(y4, hw, CONF, IOU, MAX_DET, only_p3p4=True)[0]["dets"].detach().cpu().numpy()
    d4, df = post["P4"]["dets"], post["Full"]["dets"]
    same34 = bool(len(only34) == len(d4) and (len(d4) == 0 or np.allclose(only34, d4, atol=1e-5)))
    if len(d4) and len(df):
        iou = box_iou(torch.as_tensor(d4[:, :4]), torch.as_tensor(df[:, :4])).numpy()
        same = (iou >= 0.999) & (np.abs(d4[:, 4:5] - df[None, :, 4]) < 1e-3)
        n4_in_full, nf_in_p4 = int(same.any(1).sum()), int(same.any(0).sum())
    else:
        n4_in_full = nf_in_p4 = 0
    return {
        "p5_max_score_P4mode": float(p5_p4.max()), "p5_n_ge_conf_P4mode": int((p5_p4.amax(0) >= CONF).sum()),
        "p5_n_survive_nms_P4mode": int((post["P4"]["scale"] == 2).sum()),
        "p5_max_score_Full": float(p5_f.max()), "p5_n_ge_conf_Full": int((p5_f.amax(0) >= CONF).sum()),
        "raw_P34_maxabsdiff_P4_vs_Full": float((y4[:, :, :a34] - yf[:, :, :a34]).abs().max()),
        "raw_P3_maxabsdiff_P3mode_vs_Full": float((ys["P3"][:, :, :rngs[0][1]] - yf[:, :, :rngs[0][1]]).abs().max()),
        "P4_equals_P34only": same34, "n_P4": int(len(d4)), "n_Full": int(len(df)),
        "n_P4_dets_not_in_Full": int(len(d4) - n4_in_full), "n_Full_dets_not_in_P4": int(len(df) - nf_in_p4),
    }


def build(args, seed, split):
    tag = tag_of(args.imgsz, args.fp16, args.limit)
    out = cache_path(args, seed, split, tag)
    if out.exists() and not args.force:
        print(f"[cache] {out} exists -- skip")
        return
    rd = run_dir(args, seed)
    wfile = rd / "weights" / "best.pt"
    tm = load_truncated(wfile, "cuda")
    if args.fp16:
        tm.net.half()
    heads = build_heads("cuda")
    ck = torch.load(rd / "heads.pt", map_location="cuda")
    heads["P3"].load_state_dict(ck["P3"])
    heads["P4"].load_state_dict(ck["P4"])
    heads.eval()
    hw = (args.imgsz, args.imgsz)
    paths = read_list(split)
    if args.limit:
        paths = paths[: args.limit]
    recs, t0 = [], time.time()
    for k, p in enumerate(paths):
        x, meta = load_image(p, args.imgsz, "cuda")
        if args.fp16:
            x = x.half()
        gt = load_gt(p, meta)
        with torch.no_grad():
            r = tm.detect_paths(x)
            ys = {q: r[q].float() for q in PATHS}
            f3, f4 = r["F3"].float(), r["F4"].float()
            s3 = torch.sigmoid(heads["P3"].logits(f3)).item()
            s4 = torch.sigmoid(heads["P4"].logits(f4)).item()
            v3 = f3.mean((2, 3))[0].cpu().numpy()
            v4 = f4.mean((2, 3))[0].cpu().numpy()
            post = {q: _pack(tm.postprocess(ys[q], hw, CONF, IOU, MAX_DET)[0]) for q in PATHS}
            post["P4_300"] = _pack(tm.postprocess(ys["P4"], hw, CONF, IOU, 300)[0])
            post["Full_300"] = _pack(tm.postprocess(ys["Full"], hw, CONF, IOU, 300)[0])
            zp = zero_pad_diag(tm, ys, post, hw)
        rec = {"name": p.name, "gt": gt.astype(np.float32), "ratio": meta["ratio"], "pad": meta["pad"],
               "orig_shape": meta["orig_shape"], "s_P3": s3, "s_P4": s4, "v3": v3, "v4": v4, "zp": zp}
        rec.update(post)
        rec["cbar"] = {q: float(post[q]["dets"][:, 4].mean()) if len(post[q]["dets"]) else 0.0 for q in PATHS}
        tp = {q: tp_for(post[q]["dets"], gt) for q in PATHS}
        for q in ("P4", "Full"):  # max_det 300 = first 300 rows of the sorted max_det 1000 result (verified)
            d300 = post[q + "_300"]["dets"]
            tp[q + "_300"] = tp[q][:300] if np.array_equal(d300, post[q]["dets"][:300]) else tp_for(d300, gt)
            rec.setdefault("_300_is_prefix", {})[q] = bool(np.array_equal(d300, post[q]["dets"][:300]))
        rec["tp"] = tp
        recs.append(rec)
        if (k + 1) % 100 == 0 or k + 1 == len(paths):
            print(f"[cache] {run_name(seed)} {split}: {k+1}/{len(paths)}  {time.time()-t0:.0f}s", flush=True)
    meta = {"seed": str(seed), "split": split, "imgsz": args.imgsz, "fp16": args.fp16, "limit": args.limit,
            "weights": str(wfile), "heads": str(rd / "heads.pt"), "conf": CONF, "iou": IOU, "max_det": MAX_DET,
            "n_images": len(recs), "heads_meta": ck.get("meta", {}), "torch": torch.__version__}
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"meta": meta, "recs": recs}, f, protocol=4)
    # summary
    ev = Evaluator(recs, keys=("P3", "P4", "Full", "P4_300", "Full_300"))
    summ = {"meta": {k: v for k, v in meta.items() if k != "heads_meta"}, "map": {}, "n_gt": ev.n_gt,
            "mean_dets_per_image": {}, "n_images_hitting_max_det": {}}
    for key in ("P3", "P4", "Full", "P4_300", "Full_300"):
        m50, m5095, P, R = ev.map(key=key)
        summ["map"][key] = {"mAP50": m50, "mAP50-95": m5095, "P": P, "R": R}
        summ["mean_dets_per_image"][key] = ev.n_dets(key=key) / len(recs)
    summ["n_images_hitting_max_det"] = {
        "Full@1000": int(sum(len(r["Full"]["dets"]) >= MAX_DET for r in recs)),
        "Full_300": int(sum(len(r["Full_300"]["dets"]) >= 300 for r in recs))}
    summ["max_det_300_is_prefix_of_1000"] = bool(all(all(r["_300_is_prefix"].values()) for r in recs))
    jdump(summ, out_file(args, "cache_summary", seed, split, tag, "json"))
    print(f"[cache] saved {out}  mAP50 Full={summ['map']['Full']['mAP50']:.4f} P4={summ['map']['P4']['mAP50']:.4f} "
          f"P3={summ['map']['P3']['mAP50']:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, split="both")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--fp16", action="store_true")
    a = resolve(ap.parse_args())
    for seed in a.seeds:
        for split in splits_of(a):
            build(a, seed, split)


if __name__ == "__main__":
    main()
