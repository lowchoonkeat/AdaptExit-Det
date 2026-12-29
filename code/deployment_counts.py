"""Detections per image at deployment thresholds, from cached test predictions (no GPU).

For Full and fixed P4 and every seed: mean detections per image with confidence >= 0.25 and number of images
reaching the 1000-detection limit at confidence 0.001 (all cached detections) and at >= 0.25.
Needs runs/seed{S}/cache_test.pkl (cache_predictions.py).  Output: results/deployment_counts.json

  python code/deployment_counts.py
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

SEEDS = [42, 123, 456, 789, 1024]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"))
    a = ap.parse_args()
    per = {}
    for s in SEEDS:
        with open(Path(a.root) / "runs" / f"seed{s}" / "cache_test.pkl", "rb") as f:
            recs = pickle.load(f)["recs"]
        per[s] = {}
        for k in ("Full", "P4"):
            conf = [np.asarray(r[k]["dets"])[:, 4] for r in recs]
            n_all = np.array([len(c) for c in conf])
            n_25 = np.array([(c >= 0.25).sum() for c in conf])
            per[s][k] = {"n_images": len(recs), "dets_per_image_conf0001": float(n_all.mean()),
                         "dets_per_image_conf025": float(n_25.mean()),
                         "images_at_1000_conf0001": int((n_all >= 1000).sum()),
                         "images_at_1000_conf025": int((n_25 >= 1000).sum())}
        del recs
        print(s, per[s], flush=True)
    summ = {k: {m: {"mean": float(np.mean([per[s][k][m] for s in SEEDS])),
                    "sd": float(np.std([per[s][k][m] for s in SEEDS], ddof=1))}
                for m in per[SEEDS[0]][k]} for k in ("Full", "P4")}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "deployment_counts.json").write_text(json.dumps({"per_seed": per, "summary": summ}, indent=2),
                                                encoding="utf-8")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
