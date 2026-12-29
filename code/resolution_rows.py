"""Full and P4 rows of Table tab_alternatives at lower input resolution, from results/.

Accuracy: mean +- SD (ddof=1) over the five seeds of cache_summary_seed{S}_test_img{R}.json.
Latency: per seed (42, 123, 456) the mean over test images of the per-image median latency
(timing_seed{S}_test_img{R}.csv), then mean +- SD over the three seeds.  The script asserts that the Full rows
already in the table are reproduced, then writes the P4 rows after them into the table file.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
ap.add_argument("--table", default=str(Path(__file__).resolve().parents[1] / "paper_tables" / "tab_alternatives.tex"))
a = ap.parse_args()
R = Path(a.root) / "results"


def row(path, res):
    m50, m95, lat = [], [], []
    for s in (42, 123, 456, 789, 1024):
        d = json.loads((R / f"cache_summary_seed{s}_test_img{res}.json").read_text())["map"][path]
        m50.append(d["mAP50"] * 100)
        m95.append(d["mAP50-95"] * 100)
    for s in (42, 123, 456):
        with open(R / f"timing_seed{s}_test_img{res}.csv", newline="") as f:
            lat.append(np.mean([float(r[path]) for r in csv.DictReader(f)]))
    cells = [f"{np.mean(v):.2f} $\\pm$ {np.std(v, ddof=1):.2f}" for v in (m50, m95, lat)]
    name = f"Full, {res}" if path == "Full" else f"P4 exit, {res}"
    return name + " & " + " & ".join(cells) + " \\\\"


table = Path(a.table).read_text()
lines = [l for l in table.split("\n") if not re.match(r"P4 exit, (512|480|416) ", l)]
out = []
for l in lines:
    out.append(l)
    m = re.match(r"Full, (512|480|416) ", l)
    if m:
        res = int(m.group(1))
        assert row("Full", res) == l.strip(), (row("Full", res), l)
        p4 = row("P4", res)
        out.append(p4)
        print("reproduced:", l)
        print("added     :", p4)
Path(a.table).write_text("\n".join(out))
