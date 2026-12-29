"""Graphical abstract: the paper's Fig. 2 (latency vs mAP@0.5) rendered at 660 x 295 px, JPG below 45 KB.

Same data and colours as fig_pareto in make_tables.py; all numbers are read from results/stats_seed{S}.json.
Large markers: mean over five seeds with +/- 1 SD bars; small markers: individual seeds.

  python code/make_ga.py [--out graphical_abstract.jpg]
"""
import argparse
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 123, 456, 789, 1024]
W, H, DPI, MAX_BYTES = 660, 295, 100, 45_000
COLORS = {"Full": "k", "P3": "#e45756", "P4": "#4c78a8", "Adaptive_trans": "#f58518", "Adaptive_own": "#ffbf79",
          "PostNMS_trans": "#54a24b", "PostNMS_own": "#88d27a"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "figures" / "graphical_abstract.jpg"))
    a = ap.parse_args()
    stats = [json.loads((ROOT / "results" / f"stats_seed{s}.json").read_text(encoding="utf-8"))["modes"] for s in SEEDS]
    lat = {m: np.array([d[m]["latency_ms_mean"] for d in stats]) for m in COLORS}
    acc = {m: np.array([d[m]["mAP50"] * 100 for d in stats]) for m in COLORS}

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    ax = fig.add_axes([0.105, 0.17, 0.875, 0.805])
    # "own-seed" markers are drawn after (on top of) the "transferred" ones; hollow rings keep both visible
    for m, c in COLORS.items():
        ring = m == "PostNMS_own"
        ax.scatter(lat[m], acc[m], s=9, color=c, alpha=0.45, lw=0, zorder=2)
        ax.errorbar(lat[m].mean(), acc[m].mean(), xerr=lat[m].std(ddof=1), yerr=acc[m].std(ddof=1), fmt="o",
                    color=c, ms=13 if ring else 9, mfc="none" if ring else c, mew=2 if ring else 1, capsize=3,
                    elinewidth=1.3, zorder=3)

    def label(text, m, xytext, ha="center", color=None):
        ax.annotate(text, xy=(lat[m].mean(), acc[m].mean()), xytext=xytext, fontsize=10.5, fontweight="bold",
                    color=color or COLORS[m], ha=ha, va="center", zorder=4, linespacing=1.1,
                    arrowprops=dict(arrowstyle="-", color="#777777", lw=0.8, shrinkA=2, shrinkB=7))

    def txt(m):
        return f"{acc[m].mean():.2f}%, {lat[m].mean():.2f} ms"

    label(f"Fixed P4\n{txt('P4')}", "P4", (7.72, 90.38), color="#2f5f8f")
    label(f"Full\n{txt('Full')}", "Full", (8.28, 90.36))
    label("Adaptive (own-seed)", "Adaptive_own", (8.62, 90.70), color="#9a5b10")
    label("Adaptive\n(transferred)", "Adaptive_trans", (8.98, 90.33), color="#b45a00")
    label("Fixed P3", "P3", (7.66, 90.13), color="#c0302f")
    label("Post-NMS gate\n(both threshold sets)", "PostNMS_trans", (8.80, 90.07), color="#2f7a2a")

    ax.set_xlim(7.5, 9.25)
    ax.set_ylim(89.85, 90.78)
    ax.set_yticks([90.0, 90.2, 90.4, 90.6])
    ax.set_xlabel("Latency (ms), lower is better", fontsize=11, labelpad=2)
    ax.set_ylabel("mAP@0.5 (%)", fontsize=11, labelpad=2)
    ax.tick_params(labelsize=10, length=3)
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, facecolor="white")
    plt.close(fig)
    img = Image.open(buf).convert("RGB")
    assert img.size == (W, H), img.size
    for quality in range(95, 40, -3):
        out = io.BytesIO()
        img.save(out, "JPEG", quality=quality, subsampling=0, optimize=True, dpi=(DPI, DPI))
        if out.tell() < MAX_BYTES:
            break
    assert out.tell() < MAX_BYTES, out.tell()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_bytes(out.getvalue())
    print(f"wrote {Path(a.out).name}: {img.size[0]}x{img.size[1]}, {out.tell()} bytes, quality {quality}")
    for m in COLORS:
        print(f"  {m:15s} latency {lat[m].mean():.2f} ms   mAP@0.5 {acc[m].mean():.2f}")


if __name__ == "__main__":
    main()
