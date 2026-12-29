"""Latency protocol (E3 / E9): batch 1, FP32 (or --fp16), cudnn.benchmark=False, 50 warm-up iterations.

Mode A (default): interleaved comparison of up to 7 inference modes on every image
    Full | P3 | P4 | Adaptive_trans | Adaptive_own | PostNMS_trans | PostNMS_own
  * per image the modes are executed in a random order (re-drawn for every image and pass), each timed with
    torch.cuda.synchronize() before/after;  timed region = preprocessed tensor already on GPU -> end of NMS
    (confidence heads included for the Adaptive modes, Detect+NMS+mean-confidence at every stage for PostNMS);
  * Adaptive = real sequential execution (modules 0-15 -> P3 head -> exit or modules 16-18 -> P4 head -> exit or
    19-21 -> Detect+NMS); PostNMS = real Detect+NMS at each stage, gate on mean post-NMS confidence;
  * thresholds come from results/select_seed{S}.json (a mode whose thresholds are missing is skipped);
  * the whole split is traversed --passes times (default 3); the per-image median over passes is reported;
  * end-to-end latency (imread + letterbox + upload + inference + NMS) is recorded for Full and P4 as well;
  * SM clock / temperature / power are logged before and after each pass (and every 250 images).
Mode B (--stages): sequential per-stage costs A,h3,B,h4,C,D3,D4,DF (see adaptexit/common.py StageLatency); used on
    the validation split to synthesise route latencies in select_thresholds.py / ablations.py.

  python time_inference.py --seeds 42 --split test --passes 3
  python time_inference.py --seeds 42 --split val --stages
  python time_inference.py --seeds 42 --split test --fp16            # E9b
  python time_inference.py --seeds 42 --split test --imgsz 512       # E9a
"""
import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptexit.common import (STAGE_COLS, add_common_args, cache_path, jdump, load_select, mode_route,  # noqa: E402
                              out_file, resolve, run_dir, run_name, splits_of, stage_timing_path, tag_of)
from adaptexit.data import load_image, read_list  # noqa: E402
from adaptexit.heads import build_heads  # noqa: E402
from adaptexit.truncated import STOP_IDX, load_truncated  # noqa: E402
from ultralytics.utils.nms import non_max_suppression  # noqa: E402

CONF, IOU, MAX_DET = 0.001, 0.7, 1000


# ------------------------------------------------------------------ GPU state
def gpu_state():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        v = [x.strip() for x in r.stdout.strip().split(",")]
        return {"t": time.time(), "sm_mhz": float(v[0]), "mem_mhz": float(v[1]), "temp_c": float(v[2]),
                "power_w": float(v[3]), "util_pct": float(v[4])}
    except Exception as e:  # noqa: BLE001
        return {"t": time.time(), "error": str(e)}


LOCK_MHZ = 1500  # must match the on-demand scheduled task "GPU-Lock" (nvidia-smi -lgc 1500,1500)
CLOCK_LOCK = {"requested": False}


def set_clock_lock(on):
    """Lock/unlock the SM clock through the on-demand SYSTEM tasks GPU-Lock / GPU-Unlock (no UAC needed)."""
    task = "GPU-Lock" if on else "GPU-Unlock"
    try:
        r = subprocess.run(["schtasks", "/run", "/tn", task], capture_output=True, text=True)
    except OSError as e:  # schtasks not available
        print(f"[time] WARNING: cannot run schtasks ({e}); continuing without locking the SM clock", flush=True)
        return False
    if r.returncode != 0:
        print(f"[time] WARNING: scheduled task {task} not available or failed ({(r.stdout + r.stderr).strip()}); "
              f"continuing WITHOUT changing the SM clock. Lock it manually as administrator: nvidia-smi -lgc {LOCK_MHZ},{LOCK_MHZ}", flush=True)
        return False
    time.sleep(3)
    return True


def lock_clock():
    ok = set_clock_lock(True)
    st = gpu_state()
    sm = st.get("sm_mhz")
    verified = bool(ok and sm is not None and abs(sm - LOCK_MHZ) <= 15)
    CLOCK_LOCK.update({"requested": True, "target_mhz": LOCK_MHZ, "verified": verified, "sm_mhz_after_lock": sm})
    print(f"[time] SM clock lock {'OK' if verified else 'NOT VERIFIED'}: sm={sm} MHz (target {LOCK_MHZ})", flush=True)


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    r = fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3, r


# ------------------------------------------------------------------ engine
class Engine:
    def __init__(self, args, seed):
        torch.backends.cudnn.benchmark = False
        rd = run_dir(args, seed)
        self.tm = load_truncated(rd / "weights" / "best.pt", "cuda")
        self.fp16 = getattr(args, "fp16", False)
        if self.fp16:
            self.tm.net.half()
        self.heads = build_heads("cuda")
        ck = torch.load(rd / "heads.pt", map_location="cuda")
        self.heads["P3"].load_state_dict(ck["P3"])
        self.heads["P4"].load_state_dict(ck["P4"])
        self.heads.eval()
        self.imgsz = getattr(args, "imgsz", 640)

    def prep(self, path):
        x, _ = load_image(path, self.imgsz, "cuda")
        return x.half() if self.fp16 else x

    @torch.no_grad()
    def nms(self, y):
        if self.fp16:
            y = y.float()
        return non_max_suppression(y, conf_thres=CONF, iou_thres=IOU, max_det=MAX_DET, nc=1)[0]

    @torch.no_grad()
    def score(self, name, feat):
        return torch.sigmoid(self.heads[name].logits(feat.float())).item()

    @torch.no_grad()
    def detect_nms(self, path, cache):
        return self.nms(self.tm.decode(self.tm.build_feats(path, cache)))

    @staticmethod
    def mean_conf(d):
        return d[:, 4].mean().item() if len(d) else 0.0

    @torch.no_grad()
    def fixed(self, x, path):
        cache = self.tm.run_to(x, STOP_IDX[path])
        return self.detect_nms(path, cache)

    @torch.no_grad()
    def adaptive(self, x, t3, t4):
        tm = self.tm
        cache = tm.run_to(x, 15)
        if self.score("P3", tm.feature(cache, 0)) >= t3:
            return 0, self.detect_nms("P3", cache)
        tm.run_to(x, 18, cache)
        if self.score("P4", tm.feature(cache, 1)) >= t4:
            return 1, self.detect_nms("P4", cache)
        tm.run_to(x, 21, cache)
        return 2, self.detect_nms("Full", cache)

    @torch.no_grad()
    def postnms(self, x, t3, t4):
        tm = self.tm
        cache = tm.run_to(x, 15)
        d = self.detect_nms("P3", cache)
        if self.mean_conf(d) >= t3:
            return 0, d
        tm.run_to(x, 18, cache)
        d = self.detect_nms("P4", cache)
        if self.mean_conf(d) >= t4:
            return 1, d
        tm.run_to(x, 21, cache)
        return 2, self.detect_nms("Full", cache)

    @torch.no_grad()
    def stages(self, x):
        """Sequential per-stage costs (ms): A,h3,D3,B,h4,D4,C,DF (see StageLatency)."""
        tm, t = self.tm, {}
        t["A"], cache = timed(lambda: tm.run_to(x, 15))
        t["h3"], _ = timed(lambda: self.score("P3", tm.feature(cache, 0)))
        t["D3"], _ = timed(lambda: self.mean_conf(self.detect_nms("P3", cache)))
        t["B"], _ = timed(lambda: tm.run_to(x, 18, cache))
        t["h4"], _ = timed(lambda: self.score("P4", tm.feature(cache, 1)))
        t["D4"], _ = timed(lambda: self.mean_conf(self.detect_nms("P4", cache)))
        t["C"], _ = timed(lambda: tm.run_to(x, 21, cache))
        t["DF"], _ = timed(lambda: self.mean_conf(self.detect_nms("Full", cache)))
        return t

    def mode_fn(self, mode, thr):
        if mode in ("Full", "P3", "P4"):
            return lambda x: (None, self.fixed(x, mode))
        t3, t4 = thr[mode]
        if mode.startswith("Adaptive"):
            return lambda x: self.adaptive(x, t3, t4)
        return lambda x: self.postnms(x, t3, t4)


def seed_value(seed):
    return int(seed) if str(seed).isdigit() else 0


def quick_stage_means(args, seed, split, n=50):
    """Fallback for select_thresholds / ablations when no per-image stage timing exists: mean stage costs over n images."""
    eng = Engine(args, seed)
    paths = read_list(split)[:n]
    for p in paths[:10]:
        eng.stages(eng.prep(p))
    rows = [eng.stages(eng.prep(p)) for p in paths]
    return {c: float(np.mean([r[c] for r in rows])) for c in STAGE_COLS}


# ------------------------------------------------------------------ drivers
def run_stages(args, seed, split):
    tag = tag_of(args.imgsz, args.fp16, args.limit)
    out = stage_timing_path(args, seed, split, tag)
    if out.exists() and not args.force:
        print(f"[time] {out} exists -- skip")
        return
    import pandas as pd
    eng = Engine(args, seed)
    paths = read_list(split)[: args.limit] if args.limit else read_list(split)
    for i in range(args.warmup):
        eng.stages(eng.prep(paths[i % len(paths)]))
    clocks = {"before": gpu_state()}
    res = np.zeros((args.passes, len(paths), len(STAGE_COLS)))
    for ps in range(args.passes):
        for j, p in enumerate(paths):
            t = eng.stages(eng.prep(p))
            res[ps, j] = [t[c] for c in STAGE_COLS]
        print(f"[time-stages] {run_name(seed)} {split} pass {ps+1}/{args.passes}", flush=True)
    clocks["after"] = gpu_state()
    med = np.median(res, axis=0)
    df = pd.DataFrame(med, columns=STAGE_COLS)
    df.insert(0, "image", [p.name for p in paths])
    df.to_csv(out, index=False)
    jdump({"clocks": clocks, "clock_lock": dict(CLOCK_LOCK), "passes": args.passes, "warmup": args.warmup, "fp16": args.fp16, "imgsz": args.imgsz},
          out.with_suffix(".json"))
    print("[time-stages] saved", out, "mean ms:", {c: round(float(df[c].mean()), 3) for c in STAGE_COLS})


def run_modes(args, seed, split):
    import pandas as pd
    tag = tag_of(args.imgsz, args.fp16, args.limit)
    out = out_file(args, "timing", seed, split, tag)
    if out.exists() and not args.force:
        print(f"[time] {out} exists -- skip")
        return
    sel = load_select(args, seed)
    thr, modes = {}, ["Full", "P3", "P4"]
    for m in ("Adaptive_trans", "Adaptive_own", "PostNMS_trans", "PostNMS_own"):
        ctrl = "agreement" if m.startswith("Adaptive") else "postnms"
        ent = (sel or {}).get(ctrl, {}).get("transferred" if m.endswith("trans") else "own")
        if ent and ent.get("tau_p3") is not None:
            thr[m] = (ent["tau_p3"], ent["tau_p4"])
            modes.append(m)
        else:
            print(f"[time] WARNING: no thresholds for {m} -> skipped")
    if getattr(args, "modes", None):
        keep = [m.strip() for m in args.modes.split(",")]
        modes = [m for m in modes if m in keep]
    eng = Engine(args, seed)
    fns = {m: eng.mode_fn(m, thr) for m in modes}
    paths = read_list(split)[: args.limit] if args.limit else read_list(split)
    n = len(paths)
    for i in range(args.warmup):  # warm-up: every mode, cycling over images
        x = eng.prep(paths[i % n])
        for m in modes:
            fns[m](x)
        for pk in ("Full", "P4"):
            eng.fixed(eng.prep(paths[i % n]), pk)
    torch.cuda.synchronize()

    lat = {m: np.zeros((args.passes, n)) for m in modes}
    stg = {m: np.zeros((args.passes, n), np.int8) for m in modes if m in thr}
    e2e = {k: np.zeros((args.passes, n)) for k in ("Full", "P4")}
    clocks = {"passes": [], "samples": []}
    for ps in range(args.passes):
        rng = random.Random(1000 * ps + seed_value(seed))
        c0 = gpu_state()
        for j, p in enumerate(paths):
            x = eng.prep(p)
            order = modes[:]
            rng.shuffle(order)
            for m in order:
                dt, r = timed(lambda: fns[m](x))
                lat[m][ps, j] = dt
                if m in stg:
                    stg[m][ps, j] = r[0]
            o2 = ["Full", "P4"]
            rng.shuffle(o2)
            for pk in o2:
                dt, _ = timed(lambda: eng.fixed(eng.prep(p), pk))
                e2e[pk][ps, j] = dt
            if j % 250 == 0:
                clocks["samples"].append({"pass": ps, "img": j, **gpu_state()})
        c1 = gpu_state()
        clocks["passes"].append({"pass": ps, "before": c0, "after": c1})
        print(f"[time] {run_name(seed)} {split} pass {ps+1}/{args.passes}  mean ms: "
              + " ".join(f"{m}={lat[m][ps].mean():.2f}" for m in modes), flush=True)

    cols = {"image": [p.name for p in paths]}
    for m in modes:
        for ps in range(args.passes):
            cols[f"{m}_p{ps}"] = lat[m][ps]
        cols[m] = np.median(lat[m], axis=0)
    for pk in e2e:
        for ps in range(args.passes):
            cols[f"e2e_{pk}_p{ps}"] = e2e[pk][ps]
        cols[f"e2e_{pk}"] = np.median(e2e[pk], axis=0)
    for m in stg:
        cols[f"stage_{m}"] = stg[m][0]
        clocks[f"stage_unstable_{m}"] = int((stg[m].max(0) != stg[m].min(0)).sum())
    df = pd.DataFrame(cols)
    df.to_csv(out, index=False)

    # consistency of the real routes with the cached (offline) routes
    cp = cache_path(args, seed, split, tag_of(limit=args.limit))
    if args.imgsz == 640 and not args.fp16 and cp.exists():
        import pickle
        from adaptexit.common import arrays
        arr = arrays(pickle.load(open(cp, "rb")))
        for m in stg:
            exp = mode_route(m, arr, sel)
            if exp is not None and len(exp) == n:
                clocks[f"route_mismatch_vs_cache_{m}"] = int((exp != stg[m][0]).sum())
    jdump({"modes": modes, "thresholds": thr, "passes": args.passes, "warmup": args.warmup, "fp16": args.fp16,
           "imgsz": args.imgsz, "n_images": n, "cudnn_benchmark": False, "clocks": clocks, "clock_lock": dict(CLOCK_LOCK),
           "mean_ms": {c: float(df[c].mean()) for c in modes + ["e2e_Full", "e2e_P4"]}},
          out.with_suffix(".json"))
    print("[time] saved", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, split="test")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--modes", default=None, help="comma list restricting the modes timed (e.g. Full,P4)")
    ap.add_argument("--stages", action="store_true", help="per-stage sequential timing (validation split)")
    ap.add_argument("--no-lock-clock", action="store_true",
                    help=f"do not lock the SM clock at {LOCK_MHZ} MHz via the GPU-Lock / GPU-Unlock scheduled tasks")
    a = resolve(ap.parse_args())
    if not a.no_lock_clock:
        lock_clock()
    try:
        for seed in a.seeds:
            for split in splits_of(a):
                (run_stages if a.stages else run_modes)(a, seed, split)
    finally:
        if not a.no_lock_clock:
            set_clock_lock(False)
            print("[time] SM clock unlocked (nvidia-smi -rgc)", flush=True)


if __name__ == "__main__":
    main()
