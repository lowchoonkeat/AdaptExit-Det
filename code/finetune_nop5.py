"""E9c: native two-scale (no P5 branch) YOLOv8n fine-tuned from a seed's best.pt, then evaluated.

  python finetune_nop5.py --seeds 42 123 456 --epochs 20
  python finetune_nop5.py --seeds smoke --epochs 1 --fraction 0.02 --limit 20 --passes 1     # smoke test

Construction: yolov8n_nop5.yaml (modules 0-18 identical to YOLOv8n, Detect on [15, 18] as module 19).  The weights of
modules 0-18 and of the P3/P4 branches of the Detect head (cv2[0:2], cv3[0:2], DFL) are copied from best.pt
(`model.22.*` -> `model.19.*`; modules 19-21 and branch 2 of the head are dropped), saved as an Ultralytics checkpoint
runs/<run>_nop5/init.pt and fine-tuned with the standard Ultralytics pipeline (imgsz 640, batch 8, all other
hyper-parameters at the defaults used for the main training, seed/deterministic as in the main run).
Evaluation (val + test): mAP@0.5 / 0.5:0.95 (suite metrics, 640 letterbox, conf 0.001, IoU 0.7, max_det 1000) and
batch-1 FP32 latency (preprocessed tensor on GPU -> end of NMS), interleaved per image with the source model's
Full and P4 paths.  Output: results/nop5_<run>_<split>.json ; weights runs/<run>_nop5/weights/best.pt
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptexit.common import REPO_ROOT, add_common_args, jdump, out_file, resolve, run_dir, run_name, splits_of  # noqa: E402
from adaptexit.data import load_gt, load_image, read_list  # noqa: E402
from adaptexit.metrics import ap_from_tp, tp_for  # noqa: E402
from adaptexit.truncated import STOP_IDX, load_truncated  # noqa: E402
from ultralytics.utils.nms import non_max_suppression  # noqa: E402


def build_init(src_run: Path, dst_run: Path):
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    import ultralytics
    old = YOLO(str(src_run / "weights" / "best.pt")).model.float()
    sd = old.state_dict()
    # The trained head keeps the hidden width of the pretrained nc=80 head (c3 = 80); build the two-level model at nc=80
    # (same width) and swap the final 1x1 class convs for 1-class ones, so every head tensor can be copied.
    new = DetectionModel(str(Path(__file__).resolve().parent / "yolov8n_nop5.yaml"), nc=80, verbose=False)
    det = new.model[-1]
    for i in range(det.nl):
        c = det.cv3[i][2]
        det.cv3[i][2] = torch.nn.Conv2d(c.in_channels, 1, 1)
    det.nc, det.no = 1, 1 + det.reg_max * 4
    new.yaml["nc"] = 1
    nsd = new.state_dict()
    mapped, dropped = {}, []
    for k, v in sd.items():
        if k.startswith(("model.19.", "model.20.", "model.21.")):
            dropped.append(k)
            continue
        nk = "model.19." + k[len("model.22."):] if k.startswith("model.22.") else k
        if nk in nsd and nsd[nk].shape == v.shape:
            mapped[nk] = v
        else:
            dropped.append(k)
    missing = [k for k in nsd if k not in mapped]
    new.load_state_dict(mapped, strict=False)
    new.names = {0: "object"}
    ckpt = {"epoch": -1, "best_fitness": None, "model": new, "ema": None, "updates": None, "optimizer": None,
            "train_args": {}, "date": time.strftime("%Y-%m-%d"), "version": ultralytics.__version__}
    dst_run.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, dst_run / "init.pt")
    n_new = sum(p.numel() for p in new.parameters())
    print(f"[nop5] init.pt: {n_new:,} params; copied {len(mapped)} tensors, dropped {len(dropped)}, "
          f"missing (random init) {len(missing)}: {missing[:6]}")
    return dst_run / "init.pt"


def train(args, seed):
    from ultralytics import YOLO, settings
    settings.update(datasets_dir=str(REPO_ROOT / "data"), weights_dir=str(REPO_ROOT / "weights"), runs_dir=str(REPO_ROOT / "runs"))
    src = run_dir(args, seed)
    name = f"{run_name(seed)}_nop5"
    dst = args.weights_root / name
    if (dst / "DONE").exists() and not args.force:
        print(f"[nop5] {name}: DONE -- skip training")
        return dst
    init = build_init(src, dst)
    sval = int(seed) if str(seed).isdigit() else 0
    model = YOLO(str(init))
    model.train(data=str(REPO_ROOT / "code" / "sku110k_nop5.yaml"), epochs=args.epochs, imgsz=640, batch=8, seed=sval,
                deterministic=True, workers=4, fraction=args.fraction, project=str(args.weights_root), name=name,
                exist_ok=True, max_det=1000, pretrained=True)
    (dst / "DONE").write_text("finished\n")
    return dst


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    r = fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3, r


@torch.no_grad()
def evaluate(args, seed, dst):
    from ultralytics import YOLO
    torch.backends.cudnn.benchmark = False
    net = YOLO(str(dst / "weights" / "best.pt")).model.float().cuda().eval()
    tm = load_truncated(run_dir(args, seed) / "weights" / "best.pt", "cuda")

    def nms(y):
        y = y[0] if isinstance(y, (tuple, list)) else y
        return non_max_suppression(y, 0.001, 0.7, max_det=1000, nc=1)[0]

    fns = {"nop5": lambda x: nms(net(x)),
           "P4": lambda x: nms(tm.decode(tm.build_feats("P4", tm.run_to(x, STOP_IDX["P4"])))),
           "Full": lambda x: nms(tm.decode(tm.build_feats("Full", tm.run_to(x, STOP_IDX["Full"]))))}
    n_params = sum(p.numel() for p in net.parameters())
    for split in splits_of(args):
        out = out_file(args, "nop5", seed, split, ("_lim%d" % args.limit) if args.limit else "", "json")
        paths = read_list(split)[: args.limit] if args.limit else read_list(split)
        for i in range(min(args.warmup, 3 * len(paths))):
            x, _ = load_image(paths[i % len(paths)], 640, "cuda")
            for f in fns.values():
                f(x)
        tps, confs, n_gt = {k: [] for k in fns}, {k: [] for k in fns}, 0
        lat = {k: np.zeros((args.passes, len(paths))) for k in fns}
        for ps in range(args.passes):
            rng = random.Random(7 * ps + 1)
            for j, p in enumerate(paths):
                x, meta = load_image(p, 640, "cuda")
                order = list(fns)
                rng.shuffle(order)
                for k in order:
                    dt, d = timed(lambda: fns[k](x))
                    lat[k][ps, j] = dt
                    if ps == 0:
                        gt = load_gt(p, meta)
                        d = d.cpu().numpy()
                        tps[k].append(tp_for(d, gt))
                        confs[k].append(d[:, 4])
                if ps == 0:
                    n_gt += len(gt)
        res = {"seed": str(seed), "split": split, "n_images": len(paths), "params_nop5": int(n_params),
               "epochs": args.epochs, "fraction": args.fraction, "passes": args.passes, "models": {}}
        for k in fns:
            m50, m5095, P, R = ap_from_tp(np.concatenate(tps[k]) if tps[k] else np.zeros((0, 10), bool),
                                          np.concatenate(confs[k]) if confs[k] else np.zeros(0), n_gt)
            med = np.median(lat[k], axis=0)
            res["models"][k] = {"mAP50": m50, "mAP50-95": m5095, "latency_ms_mean": float(med.mean()),
                                "latency_ms_sd_images": float(med.std(ddof=1)) if len(med) > 1 else None}
        jdump(res, out)
        print(f"[nop5] {run_name(seed)} {split}: " + " | ".join(
            f"{k} mAP50={v['mAP50']:.4f} lat={v['latency_ms_mean']:.2f}ms" for k, v in res["models"].items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, split="both")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    a = resolve(ap.parse_args())
    for seed in a.seeds:
        dst = a.weights_root / f"{run_name(seed)}_nop5"
        if not a.skip_train:
            dst = train(a, seed)
        if not a.skip_eval:
            evaluate(a, seed, dst)


if __name__ == "__main__":
    main()
