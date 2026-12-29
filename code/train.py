"""Fine-tune YOLOv8n on SKU-110K (single class) with Ultralytics defaults (paper, Training Procedure).

  python train.py --seed 42 --epochs 50 --name seed42
  python train.py --seed 0 --epochs 1 --fraction 0.05 --name smoke

Resumable: if runs/<name>/weights/last.pt exists and training is unfinished, training resumes;
if it is finished (final checkpoint stripped) nothing is done. A DONE marker is written at completion.
Everything else is the Ultralytics default (optimizer=auto, lr0=0.01, lrf=0.01, momentum=0.937,
weight_decay=5e-4, warmup_epochs=3, mosaic=1.0, close_mosaic=10, hsv/translate/scale/fliplr defaults,
auto_augment=randaugment, AMP on).  Validation max_det=1000.
"""
import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--name", type=str, default=None)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    name = a.name or f"seed{a.seed}"

    from ultralytics import YOLO, settings
    settings.update(datasets_dir=str(REPO_ROOT / "data"), weights_dir=str(REPO_ROOT / "weights"), runs_dir=str(REPO_ROOT / "runs"))

    run_dir = REPO_ROOT / "runs" / name
    last = run_dir / "weights" / "last.pt"
    done = run_dir / "DONE"
    if done.exists():
        print(f"[train.py] {name}: DONE marker present, skipping")
        return 0
    resume = False
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck.get("optimizer") is None:  # stripped => training finished
            print(f"[train.py] {name}: last.pt is a final checkpoint; marking DONE")
            done.write_text("finished\n")
            return 0
        resume = True
        print(f"[train.py] {name}: resuming from epoch {ck.get('epoch')}")

    if resume:
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        model = YOLO(str(REPO_ROOT / "weights" / "yolov8n.pt"))
        model.train(
            data=str(REPO_ROOT / "code" / "sku110k.yaml"),
            epochs=a.epochs, imgsz=640, batch=a.batch, seed=a.seed, deterministic=True,
            workers=a.workers, fraction=a.fraction,
            project=str(REPO_ROOT / "runs"), name=name, exist_ok=True,
            max_det=1000,          # validation max_det (SKU-110K images contain hundreds of objects)
        )
    done.write_text("finished\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
