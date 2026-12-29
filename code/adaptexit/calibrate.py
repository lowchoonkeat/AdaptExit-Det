"""Calibrate the P3/P4 confidence heads against the frozen detector's full-path detections.

  python calibrate.py --seed 42            # uses runs/seed42/weights/best.pt -> runs/seed42/heads.pt
  python calibrate.py --seed 0 --name smoke --n 16

512 training images are sampled with random.Random(seed) and their file names stored in
<run>/calib_images.txt.  Detector frozen (eval, no_grad); heads: Adam lr 1e-3, BCE vs agreement target
a_k (Eq. 3-6), 3 epochs, batch size 1, default PyTorch init.  Because the detector is frozen and the heads start
with global average pooling, the pooled F3/F4 vectors are computed once and reused every epoch
(mathematically identical to recomputing them).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as Fn

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from adaptexit.agreement import agreement_target  # noqa: E402
from adaptexit.data import load_image, read_list  # noqa: E402
from adaptexit.heads import build_heads  # noqa: E402
from adaptexit.truncated import load_truncated  # noqa: E402

REPO_ROOT = CODE.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--name", type=str, default=None, help="run dir name under runs/ (default seed{S})")
    ap.add_argument("--weights", type=str, default=None)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--runs-root", type=str, default=str(REPO_ROOT / "runs"), help="directory holding the run dirs")
    a = ap.parse_args()
    name = a.name or f"seed{a.seed}"
    run = Path(a.runs_root) / name
    weights = a.weights or str(run / "weights" / "best.pt")
    run.mkdir(parents=True, exist_ok=True)

    imgs = read_list("train")
    sel = sorted(random.Random(a.seed).sample(range(len(imgs)), a.n))
    sel_paths = [imgs[i] for i in sel]
    (run / "calib_images.txt").write_text("\n".join(p.name for p in sel_paths) + "\n")

    tm = load_truncated(weights, a.device)
    for p in tm.net.parameters():
        p.requires_grad_(False)
    torch.manual_seed(a.seed)
    heads = build_heads(a.device)

    # ---- precompute pooled features and agreement targets
    t0 = time.time()
    v3, v4, a3, a4 = [], [], [], []
    for k, p in enumerate(sel_paths):
        x, _ = load_image(p, 640, a.device)
        with torch.no_grad():
            r = tm.detect_paths(x)
            d = {q: tm.postprocess(r[q], (640, 640))[0]["dets"].cpu() for q in ("P3", "P4", "Full")}
        full = d["Full"]
        a3.append(agreement_target(d["P3"][:, :4], d["P3"][:, 4], full[:, :4], full[:, 4]))
        a4.append(agreement_target(d["P4"][:, :4], d["P4"][:, 4], full[:, :4], full[:, 4]))
        v3.append(r["F3"].mean(dim=(2, 3)).squeeze(0).cpu())
        v4.append(r["F4"].mean(dim=(2, 3)).squeeze(0).cpu())
    v3, v4 = torch.stack(v3).to(a.device), torch.stack(v4).to(a.device)
    a3, a4 = torch.tensor(a3, device=a.device), torch.tensor(a4, device=a.device)
    print(f"precompute {time.time()-t0:.1f}s; target mean a_P3={a3.mean():.4f} a_P4={a4.mean():.4f}")

    # ---- train heads
    opt = torch.optim.Adam(heads.parameters(), lr=a.lr)
    rng = random.Random(a.seed)
    log = []
    for ep in range(a.epochs):
        order = list(range(len(sel_paths)))
        rng.shuffle(order)
        tot = {"P3": 0.0, "P4": 0.0}
        for i in order:  # batch size 1
            l3 = Fn.binary_cross_entropy_with_logits(heads["P3"].logits_from_pooled(v3[i:i + 1]), a3[i:i + 1])
            l4 = Fn.binary_cross_entropy_with_logits(heads["P4"].logits_from_pooled(v4[i:i + 1]), a4[i:i + 1])
            opt.zero_grad()
            (l3 + l4).backward()
            opt.step()
            tot["P3"] += l3.item()
            tot["P4"] += l4.item()
        rec = {"epoch": ep + 1, "bce_P3": tot["P3"] / len(order), "bce_P4": tot["P4"] / len(order)}
        log.append(rec)
        print(rec)
    with torch.no_grad():
        s3 = torch.sigmoid(heads["P3"].logits_from_pooled(v3)); s4 = torch.sigmoid(heads["P4"].logits_from_pooled(v4))
    summary = {"score_P3_mean": s3.mean().item(), "score_P4_mean": s4.mean().item(),
               "mae_P3": (s3 - a3).abs().mean().item(), "mae_P4": (s4 - a4).abs().mean().item()}
    print(summary)
    torch.save({"P3": heads["P3"].state_dict(), "P4": heads["P4"].state_dict(),
                "meta": {"seed": a.seed, "n": a.n, "epochs": a.epochs, "lr": a.lr, "weights": weights,
                         "log": log, "summary": summary}}, run / "heads.pt")
    (run / "calibration_log.json").write_text(json.dumps({"log": log, "summary": summary}, indent=2))
    print("saved", run / "heads.pt")


if __name__ == "__main__":
    main()
