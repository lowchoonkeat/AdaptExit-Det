"""Train the confidence heads of every seed.

  python run_calibration.py --seeds 42 123 456 789 1024                  # default config 0.4/0.3/0.3, hidden 128
  python run_calibration.py --seeds smoke --n 16                          # smoke (non-numeric seed -> seed value 0)
  python run_calibration.py --seeds 42 --config w_count                   # ablation config -> runs/seed42/heads_w_count.pt

The default config calls calibrate.py (writes runs/<run>/heads.pt, calib_images.txt, calibration_log.json).
Other config names (see adaptexit/headtrain.py CONFIGS) are trained offline from the calibration cache and saved as
heads_<config>.pt (same file layout).  Skips a seed whose output exists unless --force.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptexit.common import CODE, add_common_args, resolve, run_dir, run_name  # noqa: E402
from adaptexit.headtrain import CONFIGS, build_calib_cache, train_heads  # noqa: E402
from adaptexit.truncated import load_truncated  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, split=None, limit=False)
    ap.add_argument("--config", default="default", choices=list(CONFIGS))
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=3)
    a = resolve(ap.parse_args())
    for seed in a.seeds:
        rd = run_dir(a, seed)
        sval = int(seed) if str(seed).isdigit() else 0
        if a.config == "default":
            out = rd / "heads.pt"
            if out.exists() and not a.force:
                print(f"[calib] {out} exists -- skip")
                continue
            cmd = [sys.executable, str(CODE / "adaptexit" / "calibrate.py"), "--seed", str(sval), "--name",
                   run_name(seed), "--n", str(a.n), "--epochs", str(a.epochs), "--runs-root", str(a.weights_root)]
            print("[calib]", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)
        else:
            out = rd / f"heads_{a.config}.pt"
            if out.exists() and not a.force:
                print(f"[calib] {out} exists -- skip")
                continue
            hidden, w = CONFIGS[a.config]
            tm = load_truncated(rd / "weights" / "best.pt", "cuda")
            cc = build_calib_cache(rd, tm)
            heads, info = train_heads(cc, hidden, w, sval, a.epochs)
            torch.save({"P3": heads["P3"].state_dict(), "P4": heads["P4"].state_dict(),
                        "meta": {"config": a.config, "hidden": hidden, "weights": w, "seed": sval, **info}}, out)
            print("[calib] saved", out, info)


if __name__ == "__main__":
    main()
