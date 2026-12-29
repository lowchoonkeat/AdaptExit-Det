"""Shared helpers of the evaluation suite: paths, seeds, cache I/O, route construction, stage latency.

Conventions
-----------
* A "seed" is an int (runs/seed{S}) or a free name (e.g. ``smoke`` -> runs/smoke).  Non-numeric seeds send their
  outputs to results/_smoke unless ``--out`` is given.
* Cache file:   <weights-root>/<run>/cache_<split><suffix>.pkl   (suffix: _img512 / _fp16 / _lim20 ...)
* Routes: integer array per image, 0 = exit at P3, 1 = exit at P4, 2 = full path.
* Controllers:  agreement   -> exit if s_P3 >= tau3, else if s_P4 >= tau4, else full
                postnms     -> same with s_k = mean post-NMS detection confidence of stage k
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE.parent
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

DEFAULT_SEEDS = [42, 123, 456, 789, 1024]
PATHS = ("P3", "P4", "Full")
MODES = ("Full", "P3", "P4", "Adaptive_trans", "Adaptive_own", "PostNMS_trans", "PostNMS_own")
CONTROLLERS = ("agreement", "postnms")

# threshold grids (fixed in advance; see README / REPRODUCE.md)
COARSE_T3 = [0.88, 0.90, 0.92, 0.94]
COARSE_T4 = [0.97, 0.98, 0.99, 0.995]
FINE_T3 = [round(0.85 + 0.01 * i, 3) for i in range(14)]        # 0.85 .. 0.98
FINE_T4 = [round(0.95 + 0.005 * i, 4) for i in range(10)]       # 0.95 .. 0.995
MAX_DROP_PTS = 1.0
EXIT_MIN, EXIT_MAX = 0.05, 0.95


# ------------------------------------------------------------------ seeds / paths
def run_name(seed) -> str:
    return f"seed{seed}" if str(seed).isdigit() else str(seed)


def seed_label(seed) -> str:
    return run_name(seed)


def parse_seeds(s) -> list:
    if isinstance(s, (list, tuple)):
        items = list(s)
    else:
        items = str(s).replace(",", " ").split()
    return [int(x) if str(x).isdigit() else str(x) for x in items]


def add_common_args(ap: argparse.ArgumentParser, split: str | None = "test", limit: bool = True):
    ap.add_argument("--seeds", nargs="+", default=[str(s) for s in DEFAULT_SEEDS],
                    help="seed numbers or run names (e.g. smoke)")
    ap.add_argument("--weights-root", default=str(REPO_ROOT / "runs"), help="directory holding <run>/weights/best.pt")
    ap.add_argument("--out", default=None, help="results dir (default results/, or results/_smoke for non-numeric seeds)")
    if split is not None:
        ap.add_argument("--split", default=split, help="val | test | both")
    if limit:
        ap.add_argument("--limit", type=int, default=None, help="use only the first N images (smoke tests)")
    ap.add_argument("--force", action="store_true", help="recompute even if the output exists")
    return ap


def resolve(args):
    """Normalise parsed args in place: seeds list, Path objects, output dir."""
    args.seeds = parse_seeds(args.seeds)
    args.weights_root = Path(args.weights_root)
    if args.out is None:
        smoke = any(not str(s).isdigit() for s in args.seeds)
        args.out = REPO_ROOT / "results" / ("_smoke" if smoke else "")
    args.out = Path(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    return args


def splits_of(args):
    sp = getattr(args, "split", "test")
    return ["val", "test"] if sp == "both" else [sp]


def tag_of(imgsz: int = 640, fp16: bool = False, limit: int | None = None) -> str:
    t = ""
    if imgsz != 640:
        t += f"_img{imgsz}"
    if fp16:
        t += "_fp16"
    if limit:
        t += f"_lim{limit}"
    return t


def run_dir(args, seed) -> Path:
    return args.weights_root / run_name(seed)


def cache_path(args, seed, split, tag="") -> Path:
    return run_dir(args, seed) / f"cache_{split}{tag}.pkl"


def load_cache(args, seed, split, tag=""):
    p = cache_path(args, seed, split, tag)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing -- run cache_predictions.py first")
    with open(p, "rb") as f:
        return pickle.load(f)


def out_file(args, stem: str, seed=None, split=None, tag="", ext="csv") -> Path:
    parts = [stem]
    if seed is not None:
        parts.append(seed_label(seed))
    if split is not None:
        parts.append(split)
    return args.out / ("_".join(parts) + tag + f".{ext}")


def jdump(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_jdefault), encoding="utf-8")


def _jdefault(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def jload(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ cache -> arrays
def arrays(cache) -> dict:
    """Per-image score / count arrays from a cache dict."""
    recs = cache["recs"]
    a = {
        "names": [r["name"] for r in recs],
        "s3": np.array([r["s_P3"] for r in recs], np.float64),
        "s4": np.array([r["s_P4"] for r in recs], np.float64),
        "c3": np.array([r["cbar"]["P3"] for r in recs], np.float64),
        "c4": np.array([r["cbar"]["P4"] for r in recs], np.float64),
        "cf": np.array([r["cbar"]["Full"] for r in recs], np.float64),
        "n_gt": np.array([len(r["gt"]) for r in recs]),
    }
    return a


def route_from_scores(sc3, sc4, t3: float, t4: float) -> np.ndarray:
    """0 = P3 exit, 1 = P4 exit, 2 = full (Eq. 7 of the paper)."""
    sc3, sc4 = np.asarray(sc3), np.asarray(sc4)
    return np.where(sc3 >= t3, 0, np.where(sc4 >= t4, 1, 2)).astype(np.int8)


def stage_share(route) -> dict:
    n = max(len(route), 1)
    return {"P3": float((route == 0).sum() / n), "P4": float((route == 1).sum() / n),
            "Full": float((route == 2).sum() / n)}


def fixed_route(n: int, path: str) -> np.ndarray:
    return np.full(n, {"P3": 0, "P4": 1, "Full": 2}[path], np.int8)


def mode_route(mode: str, arr: dict, sel: dict | None) -> np.ndarray | None:
    """Route array of an evaluation mode.  sel = select_seed{S}.json content (None -> adaptive modes unavailable)."""
    n = len(arr["s3"])
    if mode in PATHS:
        return fixed_route(n, mode)
    if sel is None:
        return None
    ctrl = "agreement" if mode.startswith("Adaptive") else "postnms"
    which = "transferred" if mode.endswith("trans") else "own"
    ent = sel.get(ctrl, {}).get(which)
    if not ent or ent.get("tau_p3") is None:
        return None
    if ctrl == "agreement":
        return route_from_scores(arr["s3"], arr["s4"], ent["tau_p3"], ent["tau_p4"])
    return route_from_scores(arr["c3"], arr["c4"], ent["tau_p3"], ent["tau_p4"])


# ------------------------------------------------------------------ stage latency (E4/E5 synthesis)
STAGE_COLS = ["A", "h3", "B", "h4", "C", "D3", "D4", "DF"]


class StageLatency:
    """Per-image stage latencies [ms] aligned to a cache's image order.

    A  modules 0-15 (to F3)          h3 / h4  confidence heads (pool+MLP+item)
    B  modules 16-18 (to F4)         D3/D4/DF Detect decode + NMS (+ mean-confidence) at P3 / P4 / Full
    C  modules 19-21 (to F5)
    ``source`` documents where the numbers came from (per-image measurement or mean fallback)."""

    def __init__(self, cols: dict, source: str):
        self.cols = {k: np.asarray(v, np.float64) for k, v in cols.items()}
        self.source = source

    @property
    def n(self):
        return len(next(iter(self.cols.values())))

    def mean(self) -> "StageLatency":
        return StageLatency({k: np.full(self.n, v.mean()) for k, v in self.cols.items()}, self.source + "+mean")

    def route_latency(self, controller: str) -> np.ndarray:
        """(3, n): latency if the image exits at P3 / P4 / Full under the given controller (sequential execution)."""
        c = self.cols
        if controller == "agreement":
            return np.stack([c["A"] + c["h3"] + c["D3"],
                             c["A"] + c["h3"] + c["B"] + c["h4"] + c["D4"],
                             c["A"] + c["h3"] + c["B"] + c["h4"] + c["C"] + c["DF"]])
        if controller == "postnms":
            return np.stack([c["A"] + c["D3"],
                             c["A"] + c["D3"] + c["B"] + c["D4"],
                             c["A"] + c["D3"] + c["B"] + c["D4"] + c["C"] + c["DF"]])
        if controller == "fixed":
            return np.stack([c["A"] + c["D3"], c["A"] + c["B"] + c["D4"], c["A"] + c["B"] + c["C"] + c["DF"]])
        raise ValueError(controller)

    def latency_of(self, controller: str, route: np.ndarray) -> np.ndarray:
        lat = self.route_latency(controller)
        return lat[route, np.arange(len(route))]


def stage_timing_path(args, seed, split, tag="") -> Path:
    return out_file(args, "timing_stages", seed, split, tag)


def load_stage_latency(args, seed, split, names, tag="", allow_quick=True, quick_n=50):
    """Load results/timing_stages_seed{S}_{split}.csv aligned to `names`; falls back to a quick measurement."""
    import pandas as pd
    p = stage_timing_path(args, seed, split, tag)
    if p.exists():
        df = pd.read_csv(p).set_index("image")
        miss = [n for n in names if n not in df.index]
        if not miss:
            return StageLatency({c: df.loc[names, c].to_numpy() for c in STAGE_COLS}, f"measured-per-image:{p.name}")
        # partial overlap: fill with mean of the measured ones
        cols = {}
        for c in STAGE_COLS:
            m = df[c].mean()
            cols[c] = np.array([df.loc[n, c] if n in df.index else m for n in names])
        return StageLatency(cols, f"measured-per-image(partial {len(names)-len(miss)}/{len(names)}):{p.name}")
    if not allow_quick:
        return None
    from time_inference import quick_stage_means  # noqa: WPS433 (script module in code/)
    means = quick_stage_means(args, seed, split, n=quick_n)
    return StageLatency({c: np.full(len(names), means[c]) for c in STAGE_COLS},
                        f"mean-stage-quick({quick_n} imgs; no timing_stages file)")


# ------------------------------------------------------------------ misc
def load_select(args, seed):
    p = out_file(args, "select", seed, ext="json")
    return jload(p) if p.exists() else None


def paired_stats_text(x):
    x = np.asarray(x, float)
    return f"{x.mean():.4f} +- {x.std(ddof=1) if len(x) > 1 else float('nan'):.4f}"
