"""E8: seed-to-seed shift of the confidence-head score distributions.

  python analysis_scores.py --seeds 42 123 456 789 1024
Outputs
  results/figures/scores_cdf_<split>.pdf|png      CDFs of s_P3 and s_P4 (one line per seed)
  results/scores_quantiles.csv                    quantiles (1,5,10,25,50,75,90,95,99 %) of s_P3, s_P4 and of the post-NMS
                                                  mean confidences (cbar_P3, cbar_P4) per seed and split
  results/scores_seed_shift.json                  pairwise two-sample KS statistics and median differences between
                                                  seeds (and val-vs-test within a seed), per split and score
"""
import argparse
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as st  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptexit.common import add_common_args, arrays, jdump, load_cache, resolve, run_name, tag_of  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
QS = [1, 5, 10, 25, 50, 75, 90, 95, 99]
SCORES = {"s_P3": "s3", "s_P4": "s4", "cbar_P3": "c3", "cbar_P4": "c4"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, split="both")
    a = resolve(ap.parse_args())
    tag = tag_of(limit=a.limit)
    fig_dir = a.out / "figures"
    fig_dir.mkdir(exist_ok=True)
    data = {}
    for seed in a.seeds:
        for split in ("val", "test"):
            try:
                data[(seed, split)] = arrays(load_cache(a, seed, split, tag))
            except FileNotFoundError as e:
                print("[scores] missing:", e)
    rows = []
    for (seed, split), arr in data.items():
        for nm, k in SCORES.items():
            rows.append({"seed": run_name(seed), "split": split, "score": nm, "n": len(arr[k]),
                         "mean": arr[k].mean(), **{f"q{q}": np.percentile(arr[k], q) for q in QS}})
    pd.DataFrame(rows).to_csv(a.out / "scores_quantiles.csv", index=False)
    shift = {}
    for split in ("val", "test"):
        for nm, k in SCORES.items():
            ents = {}
            for s1, s2 in itertools.combinations([s for s in a.seeds if (s, split) in data], 2):
                x, y = data[(s1, split)][k], data[(s2, split)][k]
                ks = st.ks_2samp(x, y)
                ents[f"{run_name(s1)}_vs_{run_name(s2)}"] = {"KS": float(ks.statistic), "p": float(ks.pvalue),
                                                             "median_diff": float(np.median(x) - np.median(y))}
            shift[f"{split}:{nm}"] = {"pairs": ents,
                                      "mean_KS": float(np.mean([e["KS"] for e in ents.values()])) if ents else None,
                                      "max_KS": float(np.max([e["KS"] for e in ents.values()])) if ents else None}
    within = {}
    for seed in a.seeds:
        if (seed, "val") in data and (seed, "test") in data:
            for nm, k in SCORES.items():
                ks = st.ks_2samp(data[(seed, "val")][k], data[(seed, "test")][k])
                within[f"{run_name(seed)}:{nm}"] = {"KS_val_vs_test": float(ks.statistic), "p": float(ks.pvalue)}
    jdump({"between_seeds": shift, "val_vs_test_within_seed": within}, a.out / "scores_seed_shift.json")
    for split in ("val", "test"):
        seeds = [s for s in a.seeds if (s, split) in data]
        if not seeds:
            continue
        fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.6))
        for ax, (nm, k) in zip(axs, (("s_P3", "s3"), ("s_P4", "s4"))):
            for s in seeds:
                x = np.sort(data[(s, split)][k])
                ax.plot(x, np.arange(1, len(x) + 1) / len(x), label=f"seed {run_name(s).replace('seed', '')}", lw=1.4)
            ax.set_xlabel(nm)
            ax.set_ylabel("empirical CDF")
            ax.set_title(f"{nm} ({split})", fontsize=8)
            ax.grid(alpha=0.3)
        axs[0].legend(fontsize=7)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"scores_cdf_{split}.{ext}", dpi=200)
        plt.close(fig)
    print("[scores] done; mean pairwise KS:", {k: round(v["mean_KS"], 3) for k, v in shift.items() if v["mean_KS"] is not None})


if __name__ == "__main__":
    main()
