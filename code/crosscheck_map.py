"""Cross-check of the Full-path mAP computed from the prediction cache against Ultralytics' own validator.

  python crosscheck_map.py --seeds 42 --split val
  python crosscheck_map.py --seeds smoke --split val --limit 20

Reference: YOLO(best.pt).val(split=..., max_det=1000, conf=0.001, iou=0.7, rect=False, batch=1, imgsz=640).
Differences are expected to be small: the validator letterboxes and maps predictions back to the original image
size before matching, whereas this suite matches in the 640x640 letterboxed frame (same boxes, up to rounding).
Output: results/crosscheck_<run>_<split>.json (both numbers and the difference in points).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptexit.common import (REPO_ROOT, add_common_args, jdump, load_cache, out_file, resolve, run_dir,  # noqa: E402
                              run_name, splits_of, tag_of)
from adaptexit.data import SKU_ROOT, read_list  # noqa: E402
from adaptexit.metrics import Evaluator  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, split="val")
    a = resolve(ap.parse_args())
    from ultralytics import YOLO, settings
    settings.update(datasets_dir=str(REPO_ROOT / "data"), weights_dir=str(REPO_ROOT / "weights"), runs_dir=str(REPO_ROOT / "runs"))
    for seed in a.seeds:
        for split in splits_of(a):
            tag = tag_of(limit=a.limit)
            out = out_file(a, "crosscheck", seed, split, tag, "json")
            if out.exists() and not a.force:
                print(f"[crosscheck] {out} exists -- skip")
                continue
            ev = Evaluator(load_cache(a, seed, split, tag)["recs"])
            m50, m5095, _, _ = ev.map(key="Full")
            work = a.out / "_ultralytics_val"
            work.mkdir(parents=True, exist_ok=True)
            paths = read_list(split)[: a.limit] if a.limit else read_list(split)
            lst = work / f"{split}{tag}.txt"
            lst.write_text("\n".join(str(p) for p in paths) + "\n")
            yml = work / f"data_{split}{tag}.yaml"
            yml.write_text(f"path: {SKU_ROOT.as_posix()}\ntrain: {lst.as_posix()}\nval: {lst.as_posix()}\n"
                           f"test: {lst.as_posix()}\nnames:\n  0: object\n")
            model = YOLO(str(run_dir(a, seed) / "weights" / "best.pt"))
            r = model.val(data=str(yml), split=split, imgsz=640, batch=1, conf=0.001, iou=0.7, max_det=1000,
                          rect=False, plots=False, workers=0, verbose=False, project=str(work), name=f"{run_name(seed)}_{split}",
                          exist_ok=True, half=False)
            ref50, ref5095 = float(r.box.map50), float(r.box.map)
            res = {"seed": str(seed), "split": split, "n_images": len(paths),
                   "suite_Full": {"mAP50": m50, "mAP50-95": m5095},
                   "ultralytics_val": {"mAP50": ref50, "mAP50-95": ref5095},
                   "diff_pts": {"mAP50": (m50 - ref50) * 100, "mAP50-95": (m5095 - ref5095) * 100},
                   "note": "val(): original-resolution matching; suite: 640 letterbox-frame matching"}
            jdump(res, out)
            print(f"[crosscheck] {run_name(seed)} {split}: suite mAP50={m50:.4f} / 50-95={m5095:.4f} | "
                  f"ultralytics mAP50={ref50:.4f} / 50-95={ref5095:.4f} | diff = {res['diff_pts']['mAP50']:+.3f} / "
                  f"{res['diff_pts']['mAP50-95']:+.3f} pts")


if __name__ == "__main__":
    main()
