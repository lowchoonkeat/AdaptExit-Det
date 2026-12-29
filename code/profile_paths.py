"""E10 (profiling) and E9d (GFLOPs).

  python profile_paths.py --seeds 42 --split test --n 100
Per seed (results/profile_<run>.json): for Full and P4 on N test images (batch 1, FP32, input tensor on GPU)
  * torch.profiler: number of CUDA kernels per image, summed kernel time per image, CPU-side time of the whole call
    sequence per image, top-10 kernels;
  * per-module GPU time (CUDA events) for modules 0-21, Detect decode, NMS; per-module CPU launch time;
  * un-profiled wall-clock latency per image (synchronised) for reference.
Seed independent (results/gflops.json; fused and un-fused network): GFLOPs of the P3 / P4 / Full paths at 640x640 with thop (FLOPs = 2 x MACs):
  * 'executed': modules executed by the path + the full Detect head (the head still runs on the zero-filled maps, as in
    the implementation);  * 'active_levels_only': Detect restricted to the real feature maps (hypothetical head
    that skips zero inputs);  plus the Ultralytics get_flops() value of the native model for reference.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptexit.common import add_common_args, jdump, resolve, run_dir, run_name  # noqa: E402
from adaptexit.data import load_image, read_list  # noqa: E402
from adaptexit.truncated import STOP_IDX, load_truncated  # noqa: E402
from ultralytics.utils.nms import non_max_suppression  # noqa: E402

try:
    from thop import profile as thop_profile
except Exception:  # noqa: BLE001
    thop_profile = None


def _dev_time(e):
    for a in ("device_time", "cuda_time"):
        if hasattr(e, a):
            return getattr(e, a)
    return 0.0


def _self_dev(e):
    for a in ("self_device_time_total", "self_cuda_time_total"):
        if hasattr(e, a):
            return getattr(e, a)
    return 0.0


@torch.no_grad()
def infer(tm, x, path):
    cache = tm.run_to(x, STOP_IDX[path])
    y = tm.decode(tm.build_feats(path, cache))
    return non_max_suppression(y, 0.001, 0.7, max_det=1000, nc=1)[0]


@torch.no_grad()
def instrumented(tm, x, path, ev):
    """Per-module GPU time via CUDA events (+CPU launch time).  Returns (gpu_ms dict, cpu_ms dict)."""
    stop = STOP_IDX[path]
    cache = {"y": [None] * len(tm.layers), "x": x}
    marks, cpu = [], {}
    for i in range(stop + 1):
        m = tm.layers[i]
        xi = cache["x"]
        if m.f != -1:
            xi = cache["y"][m.f] if isinstance(m.f, int) else [xi if j == -1 else cache["y"][j] for j in m.f]
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        a.record()
        out = m(xi)
        b.record()
        cpu[f"module_{i}"] = (time.perf_counter() - t0) * 1e3
        marks.append((f"module_{i}", a, b))
        cache["y"][i] = out if i in tm.save else None
        cache["x"] = out
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    a.record()
    y = tm.decode(tm.build_feats(path, {"y": cache["y"]}))
    b.record()
    cpu["decode"] = (time.perf_counter() - t0) * 1e3
    marks.append(("decode", a, b))
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    a.record()
    non_max_suppression(y, 0.001, 0.7, max_det=1000, nc=1)
    b.record()
    cpu["nms"] = (time.perf_counter() - t0) * 1e3
    marks.append(("nms", a, b))
    torch.cuda.synchronize()
    return {k: a.elapsed_time(b) for k, a, b in marks}, cpu


def profile_seed(args, seed):
    out = args.out / f"profile_{run_name(seed)}.json"
    if out.exists() and not args.force:
        print(f"[profile] {out} exists -- skip")
        return
    torch.backends.cudnn.benchmark = False
    tm = load_truncated(run_dir(args, seed) / "weights" / "best.pt", "cuda")
    paths = read_list(args.split)[: args.n]
    xs = [load_image(p, 640, "cuda")[0] for p in paths]
    res = {"seed": str(seed), "split": args.split, "n_images": len(xs), "paths": {}}
    for _ in range(3):
        for path in ("Full", "P4"):
            for x in xs[:20]:
                infer(tm, x, path)
    from torch.profiler import ProfilerActivity, profile, record_function
    for path in ("Full", "P4"):
        # wall clock without profiler
        wall = []
        for x in xs:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            infer(tm, x, path)
            torch.cuda.synchronize()
            wall.append((time.perf_counter() - t0) * 1e3)
        # profiler
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for x in xs:
                with record_function("infer"):
                    infer(tm, x, path)
            torch.cuda.synchronize()
        evs = prof.events()
        kern = [e for e in evs if e.device_type == torch.autograd.DeviceType.CUDA
                and "Memcpy" not in e.name and "Memset" not in e.name]
        mem = [e for e in evs if e.device_type == torch.autograd.DeviceType.CUDA
               and ("Memcpy" in e.name or "Memset" in e.name)]
        infer_ev = [e for e in evs if e.name == "infer"]
        top = {}
        for e in kern:
            top.setdefault(e.name, [0, 0.0])
            top[e.name][0] += 1
            top[e.name][1] += _dev_time(e)
        top10 = sorted(top.items(), key=lambda kv: -kv[1][1])[:10]
        # per module
        gpu_rows, cpu_rows = [], []
        for x in xs:
            g, c = instrumented(tm, x, path, None)
            gpu_rows.append(g)
            cpu_rows.append(c)
        keys = list(gpu_rows[0])
        res["paths"][path] = {
            "wall_ms_mean": float(np.mean(wall)),
            "cuda_kernels_per_image": len(kern) / len(xs),
            "cuda_kernel_time_ms_per_image": sum(_dev_time(e) for e in kern) / 1e3 / len(xs),
            "memcpy_memset_events_per_image": len(mem) / len(xs),
            "cpu_time_ms_per_image_profiled_call": float(np.mean([e.cpu_time_total for e in infer_ev])) / 1e3,
            "nms_gpu_ms_mean": float(np.mean([g["nms"] for g in gpu_rows])),
            "nms_cpu_ms_mean": float(np.mean([c["nms"] for c in cpu_rows])),
            "module_gpu_ms_mean": {k: float(np.mean([g[k] for g in gpu_rows])) for k in keys},
            "module_cpu_launch_ms_mean": {k: float(np.mean([c[k] for c in cpu_rows])) for k in keys},
            "top10_kernels": [{"name": k[:90], "count_per_image": v[0] / len(xs), "ms_per_image": v[1] / 1e3 / len(xs)}
                              for k, v in top10]}
        r = res["paths"][path]
        print(f"[profile] {run_name(seed)} {path}: wall {r['wall_ms_mean']:.2f} ms, kernels/img {r['cuda_kernels_per_image']:.0f}, "
              f"kernel time {r['cuda_kernel_time_ms_per_image']:.2f} ms, CPU {r['cpu_time_ms_per_image_profiled_call']:.2f} ms, "
              f"NMS gpu {r['nms_gpu_ms_mean']:.2f} ms")
    jdump(res, out)


def _gflops_one(tm):
    x = torch.zeros(1, 3, 640, 640, device="cuda")
    mods = tm.layers
    cache = {"y": [None] * len(mods), "x": x}
    ops = []
    with torch.no_grad():
        for i in range(22):
            m = mods[i]
            xi = cache["x"]
            if m.f != -1:
                xi = cache["y"][m.f] if isinstance(m.f, int) else [xi if j == -1 else cache["y"][j] for j in m.f]
            macs, _ = thop_profile(m, (xi,), verbose=False)
            ops.append(2.0 * macs / 1e9)
            out_i = m(xi)
            cache["y"][i] = out_i if i in tm.save else None
            cache["x"] = out_i
        feats = [cache["y"][15], cache["y"][18], cache["y"][21]]
        det = tm.detect
        det_branch = []
        for lvl in range(3):
            mb = 0.0
            for seq in (det.cv2[lvl], det.cv3[lvl]):
                macs, _ = thop_profile(seq, (feats[lvl],), verbose=False)
                mb += macs
            det_branch.append(2.0 * mb / 1e9)
        macs_head, _ = thop_profile(det, (list(feats),), verbose=False)
        head_total = 2.0 * macs_head / 1e9
    full = sum(ops) + head_total
    res = {"per_module_gflops": {str(i): ops[i] for i in range(22)}, "detect_total_gflops": head_total,
           "detect_branch_gflops": {"P3": det_branch[0], "P4": det_branch[1], "P5": det_branch[2]}, "paths": {}}
    for p, s in {"P3": 15, "P4": 18, "Full": 21}.items():
        executed = sum(ops[: s + 1]) + head_total
        active = sum(ops[: s + 1]) + sum(det_branch[: {"P3": 1, "P4": 2, "Full": 3}[p]])
        res["paths"][p] = {"executed_gflops": executed, "executed_reduction_pct": 100 * (1 - executed / full),
                           "active_levels_only_gflops": active,
                           "active_levels_reduction_pct": 100 * (1 - active / full)}
    macs_whole, _ = thop_profile(tm.net, (torch.zeros(1, 3, 640, 640, device="cuda"),), verbose=False)
    res["whole_graph_thop_gflops"] = 2.0 * macs_whole / 1e9  # cross-check of the per-module sum
    return res


def gflops(args, seed):
    """GFLOPs of the three paths for the fused (inference) and the un-fused (BN kept) network."""
    import copy
    out = args.out / "gflops.json"
    if out.exists() and not args.force:
        print(f"[gflops] {out} exists -- skip")
        return
    if thop_profile is None:
        print("[gflops] thop not installed")
        return
    from adaptexit.truncated import TruncatedYOLO
    tm = load_truncated(run_dir(args, seed) / "weights" / "best.pt", "cuda")
    tmf = TruncatedYOLO(copy.deepcopy(tm.net).fuse(), "cuda")
    res = {"imgsz": 640, "flops_definition": "2 x MACs counted by thop (conv/linear; BN counted only when unfused)",
           "fused": _gflops_one(tmf), "unfused": _gflops_one(tm)}
    jdump(res, out)
    for k in ("fused", "unfused"):
        print(f"[gflops:{k}]", {p: (round(v["executed_gflops"], 3), round(v["executed_reduction_pct"], 2))
                                 for p, v in res[k]["paths"].items()}, "whole-graph thop:",
              round(res[k]["whole_graph_thop_gflops"], 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, split="test", limit=False)
    ap.add_argument("--n", type=int, default=100)
    a = resolve(ap.parse_args())
    gflops(a, a.seeds[0])
    for seed in a.seeds:
        profile_seed(a, seed)


if __name__ == "__main__":
    main()
