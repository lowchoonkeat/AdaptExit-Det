"""Fig. 1 (vector PDF): execution and decision flow of the adaptive exit, matching
code/time_inference.py Engine.adaptive() and code/adaptexit/truncated.py (modules 0-9 backbone, 10-15 FPN -> F3 (idx 15),
16-18 PAN -> F4 (idx 18), 19-21 PAN -> F5 (idx 21), 22 Detect).  Scores are computed before the Detect head; the Detect head
runs once, at the exit level.
Run: .venv/Scripts/python.exe code/make_fig1_architecture.py   ->  paper_figures/fig1_architecture_r2.pdf"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_figures" / "fig1_architecture_r2.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
W, H = 7.1, 3.6
FS, FSS = 7.0, 6.5
GRAY, BLUE, ORANGE, GREEN, YELLOW = "#D9D9D9", "#CDE3F4", "#F9D9A6", "#C9EBDD", "#FFF3B0"
EDGE, RED = "#222222", "#B2182B"

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(cx, cy, w, h, text, fc, fs=FS, weight="normal", ec=EDGE, ls="-", lw=0.8):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight=weight, zorder=3, linespacing=1.15)


def arrow(p, q, color=EDGE, lw=0.9, style="-|>"):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0,
                                                    mutation_scale=7), zorder=1)


def poly(pts, color=EDGE, lw=0.9):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, solid_capstyle="butt", zorder=1)
    arrow(pts[-2], pts[-1], color, lw)


# ---- geometry ---------------------------------------------------------------------------------------------------------
CX = [3.0, 4.6, 6.2]                     # centres of the FPN / PAN1 / PAN2 columns
BW, BH = 1.4, 0.64
Y1, Y2, Y3, Y4 = 3.1, 2.3, 1.55, 0.78  # trunk, confidence head, decision, Detect
HW, HH = 1.0, 0.42                       # confidence head box
DW, DH = 1.32, 0.62                      # diamond
TW, TH = 1.40, 0.50                      # Detect box

# trunk
box(0.45, Y1, 0.7, BH, "Input\n640×640", GRAY)
box(1.55, Y1, 1.1, BH, "Modules 0–9\nBackbone\n(always run)", GRAY)
box(CX[0], Y1, BW, BH, "Modules 10–15, FPN\n$F_3$: idx 15, 64 ch\nstride 8", GRAY, weight="normal")
box(CX[1], Y1, BW, BH, "Modules 16–18, PAN\n$F_4$: idx 18, 128 ch\nstride 16", BLUE)
box(CX[2], Y1, BW, BH, "Modules 19–21, PAN\n$F_5$: idx 21, 256 ch\nstride 32", BLUE)
arrow((0.8, Y1), (1.0, Y1))
arrow((2.1, Y1), (CX[0] - BW / 2, Y1))

# confidence heads, decisions, Detect boxes
names = [("P3", r"$s_{P3}\geq\tau_{P3}$?", "Detect($F_3$, 0, 0)\n+ NMS → P3 detections"),
         ("P4", r"$s_{P4}\geq\tau_{P4}$?", "Detect($F_3$, $F_4$, 0)\n+ NMS → P4 detections")]
for k, (nm, q, det) in enumerate(names):
    cx = CX[k]
    arrow((cx, Y1 - BH / 2), (cx, Y2 + HH / 2))
    box(cx, Y2, HW, HH, "GAP + MLP\nconfidence head\n$s_{%s}$" % nm, ORANGE, fs=FSS)
    arrow((cx, Y2 - HH / 2), (cx, Y3 + DH / 2))
    ax.add_patch(Polygon([(cx - DW / 2, Y3), (cx, Y3 + DH / 2), (cx + DW / 2, Y3), (cx, Y3 - DH / 2)],
                         closed=True, fc=YELLOW, ec=EDGE, lw=0.8, zorder=2))
    ax.text(cx, Y3, q, ha="center", va="center", fontsize=FSS, zorder=3)
    box(cx, Y4, TW, TH, det, GREEN, fs=FSS)
    arrow((cx, Y3 - DH / 2), (cx, Y4 + TH / 2))
    ax.text(cx + 0.06, Y3 - DH / 2 - 0.09, "yes", fontsize=FSS, ha="left", va="center", zorder=3)
    # "no": continue to the next stage (up into the next trunk box)
    nx = CX[k + 1] - BW / 2 - 0.1
    poly([(cx + DW / 2, Y3), (nx, Y3), (nx, Y1), (CX[k + 1] - BW / 2, Y1)])
    ax.text(cx + DW / 2 + 0.02, Y3 + 0.05, "no", fontsize=FSS, ha="left", va="bottom", zorder=3)

# full path
cx = CX[2]
arrow((cx, Y1 - BH / 2), (cx, Y4 + TH / 2))
box(cx, Y4, TW, TH, "Detect($F_3$, $F_4$, $F_5$)\n+ NMS → full detections", GREEN, fs=FSS)
ax.text(cx + 0.06, Y3 + 0.2, "both scores\nbelow threshold", fontsize=FSS, ha="left", va="center", zorder=3, color=EDGE)

# shared Detect head enclosure
ax.add_patch(Rectangle((CX[0] - TW / 2 - 0.12, Y4 - TH / 2 - 0.08), CX[2] + TW / 2 - CX[0] + TW / 2 + 0.24, TH + 0.16,
                       fc="none", ec="#009E73", lw=1.0, ls=(0, (4, 2)), zorder=0))
ax.text((CX[0] + CX[2]) / 2, Y4 - TH / 2 - 0.14,
        "One shared, frozen Detect head (module 22); per-scale branches are independent.\n"
        "0 = zero-filled input (the head keeps its three-scale interface).", fontsize=FSS, ha="center", va="top", style="italic")

# legend and notes (left, below the trunk)
ly = 2.5
for i, (c, t) in enumerate([(GRAY, "Executed on every path"), (BLUE, "Executed only if the earlier exit\nis not taken"),
                            (ORANGE, "Confidence head (trainable)"), (YELLOW, "Exit decision"),
                            (GREEN, "Detect head, run once at exit")]):
    yy = ly - [0, 0.27, 0.57, 0.8, 1.03][i]
    ax.add_patch(Rectangle((0.1, yy - 0.065), 0.2, 0.13, fc=c, ec=EDGE, lw=0.6))
    ax.text(0.38, yy, t, fontsize=FSS, va="center", ha="left", linespacing=1.1)
ax.text(0.1, 1.2, "Scores are computed before any Detect\ncall; Detect runs once, at the exit level.\n"
        "Fixed P3 / P4 always exit at that level\nand use no confidence heads.",
        fontsize=FSS, va="top", ha="left", linespacing=1.2, color=RED)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
print("wrote", OUT)
