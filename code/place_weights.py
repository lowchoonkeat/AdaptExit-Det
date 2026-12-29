"""Copy the released weights from weights/ to the locations the scripts expect.

  weights/seed{S}_best.pt       -> runs/seed{S}/weights/best.pt
  weights/seed{S}_heads.pt      -> runs/seed{S}/heads.pt
  weights/seed{S}_nop5_best.pt  -> runs/seed{S}_nop5/weights/best.pt

SHA-256 sums are checked against weights/SHA256SUMS.txt.  A runs/<run>/DONE marker is written so that
train.py and run_all.ps1 treat the runs as trained.  Existing files are not overwritten without --force.

  python code/place_weights.py
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    a = ap.parse_args()
    sums = dict(line.split()[::-1] for line in (ROOT / "weights" / "SHA256SUMS.txt").read_text().splitlines() if line.strip())
    for name, digest in sorted(sums.items()):
        src = ROOT / "weights" / name
        if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            sys.exit(f"checksum mismatch: {name}")
        stem = src.stem  # seed42_best | seed42_heads | seed42_nop5_best
        if stem.endswith("_heads"):
            dst = ROOT / "runs" / stem[:-len("_heads")] / "heads.pt"
        else:
            dst = ROOT / "runs" / stem[:-len("_best")] / "weights" / "best.pt"
        if dst.exists() and not a.force:
            print(f"keep    {dst.relative_to(ROOT)}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if not stem.endswith("_heads"):
            (dst.parents[1] / "DONE").write_text("finished\n")
        print(f"placed  {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
