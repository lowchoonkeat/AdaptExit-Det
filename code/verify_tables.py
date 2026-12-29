"""Recompute the tables from results/ (no GPU, no dataset, no weights) and compare them with the shipped ones.

The repository is not modified: code/ and results/ are copied to a temporary directory and the scripts run there.
Compared:
  results/tables/*.tex           written by make_tables.py
  results/stage_consistency.csv  written by check_stage_consistency.py
  paper_tables/*.tex             written by make_manuscript_tables.py (the tables as typeset in the paper)
Four paper tables use shortened headers and rounding chosen for the column width; for those, every number of the paper
table must equal a regenerated number at the precision printed in the paper.

  python code/verify_tables.py [--keep DIR]
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAYOUT_ONLY = {"tab_gflops.tex", "tab_maxdet.tex", "tab_profile.tex", "tab_source_scale.tex"}
SCRIPTS = ["make_tables.py", "check_stage_consistency.py", "make_fine_grid_figure.py", "make_manuscript_tables.py"]


def norm(p: Path) -> str:
    return p.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n").rstrip("\n")


def numbers(text: str) -> list:
    """Numbers in the table body (header rows excluded), as strings."""
    body = text.split("\\midrule", 1)[-1].replace("$-$", "-")
    body = body.replace("P3", "").replace("P4", "").replace("P5", "")
    return re.findall(r"-?\d+(?:\.\d+)?", body)


def covered(paper: str, generated: str) -> list:
    """Paper numbers that no generated number rounds to."""
    gen = [float(x) for x in numbers(generated)]
    missing = []
    for s in numbers(paper):
        d = len(s.split(".")[1]) if "." in s else 0
        if not any(abs(float(f"{g:.{d}f}") - float(s)) < 1e-9 for g in gen):
            missing.append(s)
    return missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", default=None, help="keep the regenerated files in this (new) directory")
    a = ap.parse_args()
    work = Path(a.keep).resolve() if a.keep else Path(tempfile.mkdtemp(prefix="verify_tables_"))
    for sub in ("code", "results"):
        shutil.copytree(ROOT / sub, work / sub, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.rmtree(work / "results" / "tables")
    (work / "results" / "stage_consistency.csv").unlink()
    for s in SCRIPTS:
        r = subprocess.run([sys.executable, str(work / "code" / s)], cwd=work, capture_output=True, text=True)
        print(f"ran {s}: exit {r.returncode}")
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-4000:])
            sys.exit(1)

    bad = 0
    pairs = [("results/tables", p.name) for p in sorted((ROOT / "results" / "tables").glob("*.tex"))]
    pairs += [("results", "stage_consistency.csv")]
    pairs += [("paper_tables", p.name) for p in sorted((ROOT / "paper_tables").glob("*.tex"))]
    for sub, name in pairs:
        ref, new = ROOT / sub / name, work / sub / name
        if not new.exists():
            status = "MISSING"
        elif sub == "paper_tables" and name in LAYOUT_ONLY:
            miss = covered(norm(ref), norm(new))
            status = f"DIFF (numbers {miss})" if miss else "numbers match (layout differs)"
        elif ref.read_bytes() == new.read_bytes():
            status = "identical (bytes)"
        elif norm(ref) == norm(new):
            status = "identical (line endings aside)"
        else:
            status = "DIFF"
        bad += status.startswith(("DIFF", "MISSING"))
        print(f"{sub}/{name}: {status}")
    print(f"{len(pairs)} files compared, {bad} mismatches")
    if a.keep:
        print("regenerated files:", work)
    else:
        shutil.rmtree(work, ignore_errors=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
