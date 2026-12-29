"""E12: qualitative comparison on three test images of low / medium / high object density.

  python qualitative.py --seeds 42
Rows = images with the 10th-percentile / median / 90th-percentile GT count of the test split; columns = GT, Full, P4, P3
(detections with conf >= 0.25).  In the P4 column, P4 boxes without a Full box at IoU >= 0.5 are drawn in red
(extra) and Full boxes without a P4 box at IoU >= 0.5 in blue (missing); the same convention is used in the P3
column relative to Full.  Output: results/figures/qualitative_<run>.pdf|png and results/qualitative_<run>.json.
"""
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from torchvision.ops import box_iou  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptexit.common import add_common_args, jdump, load_cache, resolve, run_name, tag_of  # noqa: E402
from adaptexit.data import SKU_ROOT, letterbox  # noqa: E402

CONF = 0.25


def diff_sets(a, b):
    """boxes of `a` without a partner in `b` (IoU<0.5), boxes of `b` without a partner in `a`."""
    if len(a) == 0 or len(b) == 0:
        return a, b
    iou = box_iou(torch.as_tensor(a), torch.as_tensor(b)).numpy()
    return a[iou.max(1) < 0.5], b[iou.max(0) < 0.5]


def draw(ax, img, boxes, color, lw=0.6, ls="-"):
    ax.imshow(img)
    for b in boxes:
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=color, lw=lw, ls=ls))
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, split="test")
    a = resolve(ap.parse_args())
    tag = tag_of(limit=a.limit)
    (a.out / "figures").mkdir(exist_ok=True)
    for seed in a.seeds:
        recs = load_cache(a, seed, a.split, tag)["recs"]
        ngt = np.array([len(r["gt"]) for r in recs])
        order = np.argsort(ngt, kind="stable")
        picks = [int(order[int(q * (len(order) - 1))]) for q in (0.10, 0.50, 0.90)]
        fig, axs = plt.subplots(3, 4, figsize=(7.16, 5.4))
        info = []
        for row, i in enumerate(picks):
            r = recs[i]
            im = cv2.imread(str(SKU_ROOT / "images" / r["name"]))
            im, _, _ = letterbox(im, 640)
            im = im[:, :, ::-1]
            sel = {k: r[k]["dets"][r[k]["dets"][:, 4] >= CONF][:, :4] for k in ("Full", "P4", "P3")}
            extra4, miss4 = diff_sets(sel["P4"], sel["Full"])
            extra3, miss3 = diff_sets(sel["P3"], sel["Full"])
            draw(axs[row, 0], im, r["gt"], "lime")
            axs[row, 0].set_title(f"{r['name']}  GT ({len(r['gt'])})", fontsize=6.5)
            draw(axs[row, 1], im, sel["Full"], "yellow")
            axs[row, 1].set_title(f"Full ({len(sel['Full'])})", fontsize=6.5)
            for col, (k, ex, ms) in enumerate((("P4", extra4, miss4), ("P3", extra3, miss3)), start=2):
                draw(axs[row, col], im, sel[k], "yellow")
                draw(axs[row, col], im, ex, "red", lw=1.1)
                draw(axs[row, col], im, ms, "cyan", lw=1.1, ls="--")
                axs[row, col].set_title(f"{k} ({len(sel[k])}); +{len(ex)} red, -{len(ms)} cyan", fontsize=6.5)
            info.append({"image": r["name"], "n_gt": int(len(r["gt"])), "n_Full": int(len(sel["Full"])),
                         "n_P4": int(len(sel["P4"])), "n_P3": int(len(sel["P3"])), "P4_extra": int(len(extra4)),
                         "P4_missing": int(len(miss4)), "P3_extra": int(len(extra3)), "P3_missing": int(len(miss3))})
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(a.out / "figures" / f"qualitative_{run_name(seed)}.{ext}", dpi=170)
        plt.close(fig)
        jdump({"seed": str(seed), "conf_threshold": CONF, "images": info}, a.out / f"qualitative_{run_name(seed)}.json")
        print(f"[qualitative] {run_name(seed)}:", info)


if __name__ == "__main__":
    main()
