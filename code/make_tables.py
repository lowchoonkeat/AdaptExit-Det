"""Generate every LaTeX table fragment and figure of the paper from results/ (no hand-copied numbers).

  python make_tables.py --seeds 42 123 456 789 1024
Output: results/tables/*.tex (tabular environments, \\input into the paper's table floats),
        results/figures/*.pdf|png, results/tables/_index.txt (which tables were produced / skipped and why).
Conventions: accuracy in percentage points (mAP x 100), two decimals, mean +- SD over seeds (ddof = 1; '---' when a
single seed), latency = mean over test images of the per-image median over passes (ms).
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptexit.common import (MODES, add_common_args, jload, out_file, resolve, run_name, seed_label,  # noqa: E402
                              tag_of)

MODE_LABEL = {"Full": "Full (P3+P4+P5)", "P3": "Fixed P3 exit", "P4": "Fixed P4 exit",
              "Adaptive_trans": "Adaptive (agreement), transferred thr.", "Adaptive_own": "Adaptive (agreement), own-seed thr.",
              "PostNMS_trans": "Post-NMS gating, transferred thr.", "PostNMS_own": "Post-NMS gating, own-seed thr."}
MODE_SHORT = {"Full": "Full", "P3": "P3", "P4": "P4", "Adaptive_trans": "Adapt.-trans.", "Adaptive_own": "Adapt.-own",
              "PostNMS_trans": "PostNMS-trans.", "PostNMS_own": "PostNMS-own"}
INDEX = []
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5})


# ------------------------------------------------------------------ formatting
def f2(x):
    return "---" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def pm(vals, scale=1.0, d=2):
    v = np.asarray([x for x in vals if x is not None and not np.isnan(x)], float) * scale
    if len(v) == 0:
        return "---"
    if len(v) == 1:
        return f"{v[0]:.{d}f}"
    return f"{v.mean():.{d}f} $\\pm$ {v.std(ddof=1):.{d}f}"


def pct(x, d=1):
    return "---" if x is None else f"{100 * x:.{d}f}\\%"


def tex_table(cols, header, rows, align=None, note=None):
    align = align or ("l" + "c" * (cols - 1))
    s = ["\\begin{tabular}{" + align + "}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        s.append("\\midrule" if r == "MID" else " & ".join(str(c) for c in r) + " \\\\")
    s += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(s) + "\n"


class Ctx:
    def __init__(self, a):
        self.a, self.out = a, a.out
        self.tag = tag_of(limit=a.limit)
        self.seeds = a.seeds
        (self.out / "tables").mkdir(exist_ok=True)
        (self.out / "figures").mkdir(exist_ok=True)

    def P(self, stem, seed=None, split=None, tag=None, ext="json"):
        return out_file(self.a, stem, seed, split, self.tag if tag is None else tag, ext)

    def load(self, stem, seed=None, split=None, tag=None, ext="json", required=True):
        p = self.P(stem, seed, split, tag, ext)
        if not p.exists():
            if required:
                raise FileNotFoundError(p.name)
            return None
        return jload(p) if ext == "json" else pd.read_csv(p)

    def per_seed(self, stem, split=None, tag=None, ext="json"):
        out = {}
        for s in self.seeds:
            d = self.load(stem, s, split, tag, ext, required=False)
            if d is not None:
                out[s] = d
        if not out:
            raise FileNotFoundError(f"{stem}*")
        return out

    def write(self, name, text):
        (self.out / "tables" / f"{name}.tex").write_text(text, encoding="utf-8")
        INDEX.append(f"OK      {name}.tex")

    def savefig(self, fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(self.out / "figures" / f"{name}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        INDEX.append(f"OK      figures/{name}.pdf|png")


def stage_shares_from_timing(ctx, seed, mode):
    p = ctx.P("timing", seed, "test", ext="csv")
    if not p.exists():
        return None
    df = pd.read_csv(p)
    col = f"stage_{mode}"
    if mode in ("Full", "P3", "P4"):
        return {"P3": float(mode == "P3"), "P4": float(mode == "P4"), "Full": float(mode == "Full")}
    if col not in df:
        return None
    st = df[col].to_numpy()
    return {"P3": float((st == 0).mean()), "P4": float((st == 1).mean()), "Full": float((st == 2).mean())}


def mode_table_data(ctx):
    """{mode: {'mAP50': [..per seed], 'mAP5095', 'lat', 'shares': [..]}} for modes available in stats files."""
    st = ctx.per_seed("stats", tag="")
    data = {}
    for m in MODES:
        ent = {"seeds": [], "mAP50": [], "mAP5095": [], "lat": [], "share": []}
        for s, d in st.items():
            if m in d["modes"]:
                e = d["modes"][m]
                ent["seeds"].append(s)
                ent["mAP50"].append(e["mAP50"])
                ent["mAP5095"].append(e["mAP50-95"])
                ent["lat"].append(e.get("latency_ms_mean"))
                ent["share"].append(stage_shares_from_timing(ctx, s, m))
        if ent["seeds"]:
            data[m] = ent
    return data


# ------------------------------------------------------------------ individual tables
def t_gflops(ctx):
    g = ctx.load("gflops", tag="")
    rows = []
    for p, name in (("Full", "Full (P3+P4+P5)"), ("P4", "P4 exit"), ("P3", "P3 exit")):
        f, u = g["fused"]["paths"][p], g["unfused"]["paths"][p]
        rows.append([name, f"{f['executed_gflops']:.2f}", "---" if p == "Full" else f"{f['executed_reduction_pct']:.2f}\\%",
                     f"{u['executed_gflops']:.2f}", "---" if p == "Full" else f"{u['executed_reduction_pct']:.2f}\\%",
                     f"{f['active_levels_only_gflops']:.2f}"])
    ctx.write("tab_gflops", tex_table(6, ["Inference path", "GFLOPs (fused)", "Reduction", "GFLOPs (unfused)", "Reduction",
                                          "GFLOPs, head on real levels only"], rows))


def transfer_seed(ctx):
    return 42 if 42 in ctx.seeds else ctx.seeds[0]


def t_threshold(ctx):
    ts = transfer_seed(ctx)
    g = ctx.load("val_grid_agreement", ts, tag="", ext="csv")
    sel = ctx.load("select", ts, tag="")
    g = g[g.grid == "coarse"]
    ent = sel["agreement"]["transferred"]
    rows = []
    for _, r in g.iterrows():
        chosen = abs(r.tau_p3 - ent["tau_p3"]) < 1e-9 and abs(r.tau_p4 - ent["tau_p4"]) < 1e-9
        cells = [f"{r.tau_p3:.2f}", f"{r.tau_p4:.3f}".rstrip("0") if r.tau_p4 * 1000 % 10 else f"{r.tau_p4:.2f}",
                 f"{100 * r.share_P3:.1f}", f"{100 * r.share_P4:.1f}", f"{100 * r.share_Full:.1f}",
                 f"{100 * r.map50:.2f}", f"{r.delta_map50_pts:+.2f}", f"{r.latency_ms:.2f}",
                 "yes" if r.feasible else "no"]
        if chosen:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        rows.append(cells)
    ctx.write("tab_threshold_grid", tex_table(9, ["$\\tau_{P3}$", "$\\tau_{P4}$", "P3 \\%", "P4 \\%", "Full \\%", "mAP@0.5",
                                                  "$\\Delta$ vs Full (pts)", "Latency (ms)", "Feasible"], rows))


def f_heatmaps(ctx):
    ts = transfer_seed(ctx)
    g = ctx.load("val_grid_agreement", ts, tag="", ext="csv")
    sel = ctx.load("select", ts, tag="")["agreement"]["transferred"]
    c = g[g.grid == "coarse"]
    t3s, t4s = sorted(c.tau_p3.unique()), sorted(c.tau_p4.unique())
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5))
    for ax, col, title, fmt in ((axs[0], "delta_map50_pts", "val mAP@0.5 change vs Full (pts)", "{:+.2f}"),
                                (axs[1], "latency_ms", "synthesised val latency (ms)", "{:.2f}")):
        M = np.array([[c[(c.tau_p3 == a) & (c.tau_p4 == b)][col].iloc[0] for b in t4s] for a in t3s])
        F = np.array([[bool(c[(c.tau_p3 == a) & (c.tau_p4 == b)].feasible.iloc[0]) for b in t4s] for a in t3s])
        im = ax.imshow(M, cmap="viridis", aspect="auto")
        for i in range(len(t3s)):
            for j in range(len(t4s)):
                ax.text(j, i, fmt.format(M[i, j]) + ("" if F[i, j] else "\n(infeas.)"), ha="center", va="center",
                        fontsize=7, color="white" if im.norm(M[i, j]) < 0.55 else "black")
                if abs(t3s[i] - sel["tau_p3"]) < 1e-9 and abs(t4s[j] - sel["tau_p4"]) < 1e-9:
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="red", lw=2.5))
        ax.set_xticks(range(len(t4s)), [f"{x:g}" for x in t4s])
        ax.set_yticks(range(len(t3s)), [f"{x:g}" for x in t3s])
        ax.set_xlabel("$\\tau_{P4}$")
        ax.set_ylabel("$\\tau_{P3}$")
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"Seed {run_name(ts).replace('seed', '')} validation sweep; red = selected", fontsize=9)
    fig.tight_layout()
    ctx.savefig(fig, "fig_threshold_heatmap")
    # fine grids, one panel per seed (sensitivity surface)
    seeds = [s for s in ctx.seeds if ctx.P("val_grid_agreement", s, tag="", ext="csv").exists()]
    fig, axs = plt.subplots(1, len(seeds), figsize=(3.3 * len(seeds), 3.2), squeeze=False)
    for ax, s in zip(axs[0], seeds):
        gg = ctx.load("val_grid_agreement", s, tag="", ext="csv")
        gg = gg[gg.grid == "fine"]
        t3s, t4s = sorted(gg.tau_p3.unique()), sorted(gg.tau_p4.unique())
        M = np.array([[gg[(gg.tau_p3 == a) & (gg.tau_p4 == b)].latency_ms.iloc[0] for b in t4s] for a in t3s])
        F = np.array([[bool(gg[(gg.tau_p3 == a) & (gg.tau_p4 == b)].feasible.iloc[0]) for b in t4s] for a in t3s])
        im = ax.imshow(np.where(F, M, np.nan), cmap="viridis", aspect="auto")
        ax.imshow(np.where(F, np.nan, 1.0), cmap="Greys", vmin=0, vmax=3, aspect="auto", alpha=0.5)
        so = ctx.load("select", s, tag="")["agreement"]["own"]
        ax.plot(t4s.index(min(t4s, key=lambda v: abs(v - so["tau_p4"]))),
                t3s.index(min(t3s, key=lambda v: abs(v - so["tau_p3"]))), "r*", ms=11)
        ax.set_xticks(range(0, len(t4s), 3), [f"{t4s[i]:g}" for i in range(0, len(t4s), 3)], fontsize=7)
        ax.set_yticks(range(0, len(t3s), 2), [f"{t3s[i]:g}" for i in range(0, len(t3s), 2)], fontsize=7)
        ax.set_title(f"seed {run_name(s).replace('seed', '')}", fontsize=9)
        ax.set_xlabel("$\\tau_{P4}$", fontsize=8)
        ax.set_ylabel("$\\tau_{P3}$", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Fine validation grid: synthesised latency (ms) of feasible points (grey = infeasible, star = own-seed choice)",
                 fontsize=8)
    fig.tight_layout()
    ctx.savefig(fig, "fig_threshold_heatmap_fine")


def t_main(ctx):
    d = mode_table_data(ctx)
    rows = []
    for m, e in d.items():
        sh = [s for s in e["share"] if s is not None]
        early = pm([1 - s["Full"] for s in sh], 100, 1) if sh else "---"
        rows.append([MODE_LABEL[m], pm(e["mAP50"], 100), pm(e["mAP5095"], 100), pm(e["lat"]), early + ("" if early == "---" else "\\%")])
    n = len(next(iter(d.values()))["seeds"])
    ctx.write("tab_main_results", tex_table(5, ["Inference mode", "mAP@0.5", "mAP@0.5:0.95", "Latency (ms)", "Early exits"],
                                            rows, "lcccc"))
    return n


def t_per_seed(ctx):
    d = mode_table_data(ctx)
    rows = []
    for s in ctx.seeds:
        rows.append("MID")
        for m, e in d.items():
            if s in e["seeds"]:
                i = e["seeds"].index(s)
                sh = e["share"][i]
                shs = "---" if sh is None else f"{100*sh['P3']:.1f} / {100*sh['P4']:.1f} / {100*sh['Full']:.1f}"
                rows.append([run_name(s).replace("seed", ""), MODE_SHORT[m], f2(100 * e["mAP50"][i]), f2(100 * e["mAP5095"][i]),
                             f2(e["lat"][i]), shs])
    ctx.write("tab_per_seed", tex_table(6, ["Seed", "Mode", "mAP@0.5", "mAP@0.5:0.95", "Latency (ms)", "P3 / P4 / Full (\\%)"],
                                        rows[1:], "llcccc"))


def t_stage_share(ctx):
    rows, accum = [], {"trans": [], "own": []}
    for s in ctx.seeds:
        r = [run_name(s).replace("seed", "")]
        for k, m in (("trans", "Adaptive_trans"), ("own", "Adaptive_own")):
            sh = stage_shares_from_timing(ctx, s, m)
            if sh is None:
                r += ["---"] * 3
            else:
                accum[k].append(sh)
                r += [f"{100*sh['P3']:.1f}", f"{100*sh['P4']:.1f}", f"{100*sh['Full']:.1f}"]
        rows.append(r)
    rows.append("MID")
    mr = ["mean $\\pm$ SD"]
    for k in ("trans", "own"):
        for st in ("P3", "P4", "Full"):
            mr.append(pm([x[st] for x in accum[k]], 100, 1) if accum[k] else "---")
    rows.append(mr)
    ctx.write("tab_stage_share", tex_table(7, ["Seed", "P3 \\%", "P4 \\%", "Full \\%", "P3 \\%", "P4 \\%", "Full \\%"], rows))
    # stacked bars
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.5), sharey=True)
    for ax, (k, m, title) in zip(axs, (("trans", "Adaptive_trans", "transferred thresholds"), ("own", "Adaptive_own", "own-seed thresholds"))):
        labs, shs = [], []
        for s in ctx.seeds:
            sh = stage_shares_from_timing(ctx, s, m)
            if sh:
                labs.append(run_name(s).replace("seed", ""))
                shs.append(sh)
        if not shs:
            continue
        bot = np.zeros(len(shs))
        for st, col in (("P3", "#4c78a8"), ("P4", "#f58518"), ("Full", "#54a24b")):
            v = np.array([x[st] for x in shs]) * 100
            ax.bar(labs, v, bottom=bot, label=st, color=col)
            bot += v
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("seed")
    axs[0].set_ylabel("test images (%)")
    axs[0].legend(fontsize=7.5)
    fig.tight_layout()
    ctx.savefig(fig, "fig_stage_share")


def t_trans_own(ctx):
    rows, acc = [], {}
    for s in ctx.seeds:
        sel = ctx.load("select", s, tag="")
        st = ctx.load("stats", s, tag="")
        r = [run_name(s).replace("seed", "")]
        for k, m in (("transferred", "Adaptive_trans"), ("own", "Adaptive_own")):
            e = sel["agreement"][k]
            sh = stage_shares_from_timing(ctx, s, m)
            md = st["modes"].get(m, {})
            r += [f"{e['tau_p3']:.2f} / {e['tau_p4']:.3f}", "---" if sh is None else f"{100*sh['P3']:.1f} / {100*sh['P4']:.1f} / {100*sh['Full']:.1f}",
                  f2(100 * md["mAP50"]) if md else "---", f2(md.get("latency_ms_mean")) if md else "---"]
            if md:
                acc.setdefault(k, {"map": [], "lat": []})
                acc[k]["map"].append(md["mAP50"])
                acc[k]["lat"].append(md.get("latency_ms_mean"))
        rows.append(r)
    rows.append("MID")
    rows.append(["mean $\\pm$ SD", "", "", pm(acc.get("transferred", {}).get("map", []), 100), pm(acc.get("transferred", {}).get("lat", [])),
                 "", "", pm(acc.get("own", {}).get("map", []), 100), pm(acc.get("own", {}).get("lat", []))])
    ctx.write("tab_trans_vs_own", tex_table(9, ["Seed", "$(\\tau_{P3},\\tau_{P4})$ trans.", "P3/P4/Full \\% trans.", "mAP@0.5", "Lat. (ms)",
                                                "$(\\tau_{P3},\\tau_{P4})$ own", "P3/P4/Full \\% own", "mAP@0.5", "Lat. (ms)"], rows))


def t_mechanisms(ctx):
    d = mode_table_data(ctx)
    order = [m for m in ("Full", "P4", "Adaptive_trans", "Adaptive_own", "PostNMS_trans", "PostNMS_own") if m in d]
    rows = []
    for m in order:
        e = d[m]
        sh = [s for s in e["share"] if s is not None]
        rows.append([MODE_LABEL[m], "teacher agreement (pooled-feature head)" if m.startswith("Adaptive") else
                     "post-NMS mean confidence" if m.startswith("PostNMS") else "none (static)",
                     pm(e["mAP50"], 100), pm(e["lat"]), pm([1 - s["Full"] for s in sh], 100, 1) + "\\%" if sh else "---"])
    ctx.write("tab_mechanisms", tex_table(5, ["Strategy", "Exit signal", "mAP@0.5", "Latency (ms)", "Early exits"], rows, "llccc"))


def t_ablation(ctx):
    ab = ctx.per_seed("ablation", tag="")

    def cell(cfg, key, scale=1.0, d=2):
        return pm([a["configs"][cfg][key] for a in ab.values()], scale, d)

    def share(cfg):
        vals = [a["configs"][cfg]["share"] for a in ab.values()]
        return " / ".join(pm([v[k] for v in vals], 100, 1) for k in ("P3", "P4", "Full"))

    # exit-location table
    rows = []
    for k, name in (("Full", "Full (P3+P4+P5)"), ("P3", "P3 only"), ("P4", "P4 only")):
        rows.append([name, pm([a["fixed"][k]["mAP50"] for a in ab.values()], 100),
                     pm([a["fixed"][k]["mAP50-95"] for a in ab.values()], 100),
                     pm([a["fixed"][k]["latency_ms"] for a in ab.values()]), "---"])
    rows.append(["P3+P4 adaptive (default)", cell("default", "mAP50", 100), cell("default", "mAP50-95", 100),
                 cell("default", "latency_ms"), share("default")])
    ctx.write("tab_ablation_exit", tex_table(5, ["Configuration", "mAP@0.5", "mAP@0.5:0.95", "Latency (ms)", "P3/P4/Full (\\%)"], rows, "lcccc"))
    names = {"h32": "hidden 32", "h64": "hidden 64", "default": "hidden 128 (default)", "h256": "hidden 256", "linear": "linear"}
    rows = [[names[c], cell(c, "mAP50", 100), cell(c, "mAP50-95", 100), cell(c, "latency_ms"), share(c),
             str(sum(a["configs"][c]["fallback_no_feasible_point"] for a in ab.values()))]
            for c in ("h32", "h64", "default", "h256", "linear") if c in next(iter(ab.values()))["configs"]]
    ctx.write("tab_ablation_head", tex_table(6, ["Head", "mAP@0.5", "mAP@0.5:0.95", "Latency (ms)", "P3/P4/Full (\\%)", "no feasible thr."], rows, "lccccc"))
    wn = {"default": "0.40 / 0.30 / 0.30 (default)", "w_conf": "1 / 0 / 0 (conf only)", "w_count": "0 / 1 / 0 (count only)",
          "w_iou": "0 / 0 / 1 (IoU only)", "w_50_50_0": "0.5 / 0.5 / 0", "w_50_0_50": "0.5 / 0 / 0.5", "w_0_50_50": "0 / 0.5 / 0.5",
          "w_equal": "1/3 each"}
    rows = [[wn[c], cell(c, "mAP50", 100), cell(c, "mAP50-95", 100), cell(c, "latency_ms"), share(c),
             str(sum(a["configs"][c]["fallback_no_feasible_point"] for a in ab.values()))]
            for c in wn if c in next(iter(ab.values()))["configs"]]
    ctx.write("tab_ablation_weights", tex_table(6, ["Weights (conf / count / IoU)", "mAP@0.5", "mAP@0.5:0.95", "Latency (ms)",
                                                    "P3/P4/Full (\\%)", "no feasible thr."], rows, "lccccc"))


def t_stats(ctx):
    cs = ctx.load("stats_crossseed", tag="")
    rows = []
    for key in cs["latency_ms"]:
        L = cs["latency_ms"][key]
        M = cs["mAP50_pts"].get(key)
        ci = "---" if L["ci95"] is None else f"[{L['ci95'][0]:+.2f}, {L['ci95'][1]:+.2f}]"
        mci = "---" if not M or M["ci95"] is None else f"[{M['ci95'][0]:+.2f}, {M['ci95'][1]:+.2f}]"
        rows.append([key.replace("_", "\\_").replace("-", " $-$ "), f2(L["mean"]) if L["mean"] is None else f"{L['mean']:+.2f}", ci,
                     "---" if L["p"] is None else f"{L['p']:.3f}", "---" if not M else f"{M['mean']:+.2f}", mci,
                     "---" if not M or M["p"] is None else f"{M['p']:.3f}"])
    ctx.write("tab_stats_crossseed", tex_table(7, ["Comparison (A $-$ B)", "$\\Delta$ latency (ms)", "95\\% CI", "$p$", "$\\Delta$ mAP@0.5 (pts)", "95\\% CI",
                                                   "$p$"], rows, "lcccccc"))
    # within-seed table
    per = ctx.per_seed("stats", tag="")
    rows = []
    for s, d in per.items():
        for key, L in d["latency"].items():
            M = d["map"].get(key)
            rows.append([run_name(s).replace("seed", ""), key.replace("_", "\\_").replace("-", " $-$ "),
                         f"{L['mean_diff_ms']:+.2f} [{L['ci95_lo']:+.2f}, {L['ci95_hi']:+.2f}]", f"{L['p_t']:.1e}",
                         "---" if L["wilcoxon_p"] is None else f"{L['wilcoxon_p']:.1e}",
                         "---" if not M else f"{M['mAP50_diff_pts']:+.2f} [{M['ci95_lo_pts']:+.2f}, {M['ci95_hi_pts']:+.2f}]"])
    ctx.write("tab_stats_perseed", tex_table(6, ["Seed", "Comparison (A $-$ B)", "$\\Delta$ latency ms [95\\% CI]", "paired $t$ $p$",
                                                  "Wilcoxon $p$", "$\\Delta$ mAP@0.5 pts [95\\% CI]"], rows, "llcccc"))


def t_scale(ctx):
    sc = ctx.per_seed("analysis_scale", "test")
    if all("E6_size_ap" not in v for v in sc.values()):
        raise FileNotFoundError("E6_size_ap (run without --skip-coco)")
    rows = []
    for k in ("Full", "P4", "P3"):
        rows.append([k] + [pm([v["E6_size_ap"][k][a]["AP50"] for v in sc.values()], 100) for a in ("S", "M", "L")]
                    + [pm([v["E6_size_ap"][k][a]["AP50-95"] for v in sc.values()], 100) for a in ("S", "M", "L")])
    fr = [pm([v["E6_gt_counts"]["fractions"][a] for v in sc.values()], 100, 1) + "\\%" for a in ("S", "M", "L")]
    rows.append("MID")
    rows.append(["GT share"] + fr + ["", "", ""])
    ctx.write("tab_scale_ap", tex_table(7, ["Path", "AP$_S$@0.5", "AP$_M$@0.5", "AP$_L$@0.5", "AP$_S$", "AP$_M$", "AP$_L$"], rows))
    rows = []
    for lab, key in (("all detections (conf $\\geq$ 0.001)", "all_conf>=0.001"), ("conf $\\geq$ 0.25", "conf>=0.25")):
        rows.append([lab] + [pm([v["E6b_source_scale_of_Full_dets"][key][s] for v in sc.values()], 100, 1) + "\\%" for s in ("P3", "P4", "P5")])
    ctx.write("tab_source_scale", tex_table(4, ["Full-path detections from anchors of", "P3 (stride 8)", "P4 (stride 16)", "P5 (stride 32)"], rows))


def t_density(ctx):
    sc = ctx.per_seed("analysis_scale", "test")
    rows = []
    for key, lab in (("E6c_by_gt_count_quartile", "GT objects per image"), ("E6c_by_full_ap_quartile", "Full-path per-image AP@0.5")):
        for q in range(4):
            vals = [v[key][q] for v in sc.values() if len(v[key]) > q]
            rows.append([lab if q == 0 else "", f"Q{q+1}", f"{np.mean([x['n_images'] for x in vals]):.0f}",
                         f"{np.mean([x['mean_gt_per_img'] for x in vals]):.1f}", pm([x["mAP50_Full"] for x in vals], 100),
                         pm([x["mAP50_P4"] for x in vals], 100), pm([x["diff_P4_minus_Full_pts"] for x in vals], 1)])
        rows.append("MID")
    ctx.write("tab_density", tex_table(7, ["Stratified by", "Quartile", "Images", "GT/img", "Full mAP@0.5", "P4 mAP@0.5",
                                           "P4 $-$ Full (pts)"], rows[:-1], "llccccc"))
    rows = []
    for key, lab in (("P4_higher", "P4 AP@0.5 higher than Full"), ("equal", "equal"), ("P4_lower", "P4 lower")):
        vals = [v["E6c_P4_vs_Full_per_image_AP50"][key] for v in sc.values()]
        n = [v["E6c_P4_vs_Full_per_image_AP50"]["n_images_with_gt"] for v in sc.values()]
        rows.append([lab, pm(vals, 1, 0), pm([100 * a / b for a, b in zip(vals, n)], 1, 1) + "\\%"])
    ctx.write("tab_p4_vs_full_images", tex_table(3, ["Images (test)", "count", "share"], rows))


def t_zeropad(ctx):
    sc = ctx.per_seed("analysis_scale", "test")
    z = [v["E7_zero_fill"] for v in sc.values()]
    n = [v["n_images"] for v in sc.values()]
    rows = [
        ["max P5-anchor score, P4 mode (median / max over images)", pm([x["p5_max_score_P4mode"]["median"] for x in z], 1, 4) + " / " + pm([x["p5_max_score_P4mode"]["max"] for x in z], 1, 4)],
        ["P5-anchor boxes with score $\\geq$ 0.001 per image, P4 mode (mean)", pm([x["p5_n_boxes_ge_0.001_P4mode"]["mean"] for x in z], 1, 1)],
        ["P5-derived boxes surviving NMS in the P4 path (total over test)", pm([x["p5_boxes_surviving_nms_P4mode"]["total"] for x in z], 1, 0)],
        ["images where P4 output = P3+P4-anchor-only decoding", pm([100 * x["P4_identical_to_P3P4_anchor_only_decoding"]["images_identical"] / m for x, m in zip(z, n)], 1, 1) + "\\%"],
        ["max |raw P3/P4-anchor output, P4 path $-$ Full path|", f"{max(x['raw_P3P4_anchor_block_maxabsdiff_P4_vs_Full'] for x in z):.2e}"],
        ["P4 boxes not found in Full output (per image, mean)", pm([x["boxes_P4_not_in_Full"]["mean_per_image"] for x in z], 1, 2)],
        ["Full boxes not found in P4 output (per image, mean)", pm([x["boxes_Full_not_in_P4"]["mean_per_image"] for x in z], 1, 2)],
        ["images with any P4/Full box difference", pm([100 * max(x["boxes_P4_not_in_Full"]["images_with_any"], x["boxes_Full_not_in_P4"]["images_with_any"]) / m for x, m in zip(z, n)], 1, 1) + "\\%"],
        ["mean boxes per image (P4 / Full)", pm([x["mean_boxes_per_image"]["P4"] for x in z], 1, 1) + " / " + pm([x["mean_boxes_per_image"]["Full"] for x in z], 1, 1)],
    ]
    ctx.write("tab_zeropad", tex_table(2, ["Zero-fill diagnostic (P5 input = 0), test split", "value (mean $\\pm$ SD over seeds)"], rows, "lc"))


def t_e9(ctx):
    rows = []
    # (a)/(b) from caches + timing files with tags
    def get(seedfun):
        vals = []
        for s in ctx.seeds:
            r = seedfun(s)
            if r is not None:
                vals.append(r)
        return vals

    def cs_map(s, tag, key):
        d = ctx.load("cache_summary", s, "test", tag, required=False)
        return None if d is None else d["map"][key]["mAP50"]

    def lat(s, tag, col):
        p = ctx.P("timing", s, "test", tag, "csv")
        if not p.exists():
            return None
        df = pd.read_csv(p)
        return float(df[col].mean()) if col in df else None

    cfgs = [("Full, 640 (baseline)", ctx.tag, "Full"), ("P4 exit, 640", ctx.tag, "P4")]
    for sz in (512, 480, 416):
        cfgs.append((f"Full, {sz}", tag_of(imgsz=sz, limit=ctx.a.limit), "Full"))
    cfgs += [("Full, 640 FP16", tag_of(fp16=True, limit=ctx.a.limit), "Full"), ("P4 exit, 640 FP16", tag_of(fp16=True, limit=ctx.a.limit), "P4")]
    for lab, tag, key in cfgs:
        m = [x for x in get(lambda s: cs_map(s, tag, key)) if x is not None]
        l = [x for x in get(lambda s: lat(s, tag, key)) if x is not None]
        if m:
            m5 = [ctx.load("cache_summary", s, "test", tag)["map"][key]["mAP50-95"] for s in ctx.seeds
                  if ctx.P("cache_summary", s, "test", tag).exists()]
            rows.append([lab, pm(m, 100), pm(m5, 100), pm(l) if l else "---"])
    nop = [ctx.load("nop5", s, "test", required=False) for s in ctx.seeds]
    nop = [x for x in nop if x]
    if nop:
        rows.append(["Native two-scale (no P5), fine-tuned", pm([x["models"]["nop5"]["mAP50"] for x in nop], 100),
                     pm([x["models"]["nop5"]["mAP50-95"] for x in nop], 100), pm([x["models"]["nop5"]["latency_ms_mean"] for x in nop])])
        rows.append(["  (same run) Full / P4 of the source model", pm([x["models"]["Full"]["mAP50"] for x in nop], 100) + " / " + pm([x["models"]["P4"]["mAP50"] for x in nop], 100),
                     "", pm([x["models"]["Full"]["latency_ms_mean"] for x in nop]) + " / " + pm([x["models"]["P4"]["latency_ms_mean"] for x in nop])])
    if not rows:
        raise FileNotFoundError("E9 outputs")
    ctx.write("tab_alternatives", tex_table(4, ["Variant (test)", "mAP@0.5", "mAP@0.5:0.95", "Latency (ms)"], rows, "lccc"))


def t_profile(ctx):
    pr = ctx.per_seed("profile", tag="")
    rows = []
    for k, lab in (("cuda_kernels_per_image", "CUDA kernels per image"), ("cuda_kernel_time_ms_per_image", "summed CUDA kernel time per image (ms)"),
                   ("cpu_time_ms_per_image_profiled_call", "CPU time of the inference call (ms)"), ("nms_gpu_ms_mean", "NMS (GPU events, ms)"),
                   ("wall_ms_mean", "wall-clock latency without profiler (ms)")):
        full = [v["paths"]["Full"][k] for v in pr.values()]
        p4 = [v["paths"]["P4"][k] for v in pr.values()]
        red = [100 * (1 - b / a) for a, b in zip(full, p4)]
        rows.append([lab, pm(full, 1, 2), pm(p4, 1, 2), pm(red, 1, 1) + "\\%"])
    g = ctx.load("gflops", tag="", required=False)
    if g:
        rows.append(["GFLOPs (fused, executed)", f"{g['fused']['paths']['Full']['executed_gflops']:.2f}", f"{g['fused']['paths']['P4']['executed_gflops']:.2f}",
                     f"{g['fused']['paths']['P4']['executed_reduction_pct']:.1f}\\%"])
    ctx.write("tab_profile", tex_table(4, ["Quantity (100 test images, batch 1)", "Full", "P4", "Reduction"], rows, "lccc"))
    # per-module GPU time
    v0 = next(iter(pr.values()))
    mods = [k for k in v0["paths"]["Full"]["module_gpu_ms_mean"]]
    rows = [[k.replace("_", " "), pm([v["paths"]["Full"]["module_gpu_ms_mean"][k] for v in pr.values()], 1, 3),
             pm([v["paths"]["P4"]["module_gpu_ms_mean"].get(k) for v in pr.values() if k in v["paths"]["P4"]["module_gpu_ms_mean"]], 1, 3)]
            for k in mods]
    ctx.write("tab_profile_modules", tex_table(3, ["Module", "Full GPU ms", "P4 GPU ms"], rows, "lcc"))


def t_maxdet(ctx):
    rows = []
    cs = {s: ctx.load("cache_summary", s, "test", required=False) for s in ctx.seeds}
    cs = {s: v for s, v in cs.items() if v}
    if not cs:
        raise FileNotFoundError("cache_summary")
    for key, lab in (("Full", "Full, max\\_det 1000"), ("Full_300", "Full, max\\_det 300"), ("P4", "P4, max\\_det 1000"), ("P4_300", "P4, max\\_det 300")):
        rows.append([lab, pm([v["map"][key]["mAP50"] for v in cs.values()], 100), pm([v["map"][key]["mAP50-95"] for v in cs.values()], 100),
                     pm([v["mean_dets_per_image"][key] for v in cs.values()], 1, 1)])
    rows.append(["test images with $\\geq$ 1000 Full detections", pm([v["n_images_hitting_max_det"]["Full@1000"] for v in cs.values()], 1, 0), "", ""])
    ctx.write("tab_maxdet", tex_table(4, ["Setting (test)", "mAP@0.5", "mAP@0.5:0.95", "dets / image"], rows, "lccc"))


def t_crosscheck(ctx):
    rows = []
    for s in ctx.seeds:
        for split in ("val", "test"):
            d = ctx.load("crosscheck", s, split, required=False)
            if d:
                rows.append([run_name(s).replace("seed", ""), split, f"{100*d['suite_Full']['mAP50']:.2f}", f"{100*d['ultralytics_val']['mAP50']:.2f}",
                             f"{d['diff_pts']['mAP50']:+.3f}", f"{100*d['suite_Full']['mAP50-95']:.2f}", f"{100*d['ultralytics_val']['mAP50-95']:.2f}",
                             f"{d['diff_pts']['mAP50-95']:+.3f}"])
    if not rows:
        raise FileNotFoundError("crosscheck")
    ctx.write("tab_crosscheck", tex_table(8, ["Seed", "Split", "mAP@0.5 suite", "mAP@0.5 Ultralytics", "diff", "mAP@0.5:0.95 suite", "Ultralytics", "diff"], rows))


def t_scores(ctx):
    q = pd.read_csv(ctx.out / "scores_quantiles.csv")
    sh = jload(ctx.out / "scores_seed_shift.json")
    rows = []
    for split in ("val", "test"):
        for sc in ("s_P3", "s_P4"):
            sub = q[(q.split == split) & (q.score == sc)]
            if sub.empty:
                continue
            ks = sh["between_seeds"].get(f"{split}:{sc}", {})
            rows.append([f"{sc} ({split})", pm(sub.q50.tolist(), 1, 3), f"{sub.q50.max()-sub.q50.min():.3f}",
                         pm(sub.q5.tolist(), 1, 3), pm(sub.q95.tolist(), 1, 3),
                         "---" if ks.get("mean_KS") is None else f"{ks['mean_KS']:.3f} / {ks['max_KS']:.3f}"])
    ctx.write("tab_score_shift", tex_table(6, ["Score (split)", "median (mean $\\pm$ SD over seeds)", "median range", "5\\% quantile", "95\\% quantile",
                                               "pairwise KS mean / max"], rows))


def f_pareto(ctx):
    d = mode_table_data(ctx)
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    cols = {"Full": "k", "P3": "#e45756", "P4": "#4c78a8", "Adaptive_trans": "#f58518", "Adaptive_own": "#ffbf79",
            "PostNMS_trans": "#54a24b", "PostNMS_own": "#88d27a"}
    for m, e in d.items():
        x = np.array([v for v in e["lat"] if v is not None], float)
        y = np.array(e["mAP50"]) * 100
        if len(x) != len(y) or len(x) == 0:
            continue
        ax.scatter(x, y, s=10, color=cols[m], alpha=0.35)
        ax.errorbar(x.mean(), y.mean(), xerr=x.std(ddof=1) if len(x) > 1 else 0, yerr=y.std(ddof=1) if len(y) > 1 else 0,
                    fmt="o", color=cols[m], ms=6, capsize=2, label=MODE_SHORT[m])
    ax.set_xlabel("latency (ms, mean over test images)")
    ax.set_ylabel("mAP@0.5 (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    ctx.savefig(fig, "fig_pareto")


TASKS = [("tab_gflops", t_gflops), ("tab_threshold_grid", t_threshold), ("fig_threshold_heatmap", f_heatmaps),
         ("tab_main_results", t_main), ("tab_per_seed", t_per_seed), ("tab_stage_share+fig", t_stage_share),
         ("tab_trans_vs_own", t_trans_own), ("tab_mechanisms", t_mechanisms), ("tab_ablation_*", t_ablation),
         ("tab_stats_*", t_stats), ("tab_scale_ap+source", t_scale), ("tab_density", t_density), ("tab_zeropad", t_zeropad),
         ("tab_alternatives", t_e9), ("tab_profile*", t_profile), ("tab_maxdet", t_maxdet), ("tab_crosscheck", t_crosscheck),
         ("tab_score_shift", t_scores), ("fig_pareto", f_pareto)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, split=None)
    a = resolve(ap.parse_args())
    ctx = Ctx(a)
    for name, fn in TASKS:
        try:
            fn(ctx)
        except Exception as e:  # noqa: BLE001
            INDEX.append(f"SKIPPED {name}: {type(e).__name__}: {e}")
            if not isinstance(e, FileNotFoundError):
                traceback.print_exc()
    (ctx.out / "tables" / "_index.txt").write_text("\n".join(INDEX) + "\n")
    print("\n".join(INDEX))


if __name__ == "__main__":
    main()
