"""Unit tests for adaptexit.truncated / heads.  Usage: python tests/test_truncated.py [weights.pt]"""
import sys
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from adaptexit.heads import build_heads, n_params  # noqa: E402
from adaptexit.truncated import load_truncated, anchor_ranges  # noqa: E402

REPO_ROOT = CODE.parent
weights = sys.argv[1] if len(sys.argv) > 1 else str(REPO_ROOT / "weights" / "yolov8n.pt")
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("weights:", weights, "device:", dev)

tm = load_truncated(weights, dev)
torch.manual_seed(0)
x = torch.rand(1, 3, 640, 640, device=dev)

# ---- (a) Full path == native forward
with torch.no_grad():
    native = tm.net(x)
    native = native[0] if isinstance(native, (tuple, list)) else native
    paths = tm.detect_paths(x)
    y_full_indep, _ = tm.run_path(x, "Full")
d1 = (paths["Full"] - native).abs().max().item()
d2 = (y_full_indep - native).abs().max().item()
print(f"(a) max|Full(stop-resume) - model(x)| = {d1:.3e} ; max|Full(independent) - model(x)| = {d2:.3e}")
assert torch.allclose(paths["Full"], native, atol=1e-5), "Full path != native output"
assert torch.allclose(y_full_indep, native, atol=1e-5)
# independent P3/P4 must equal the stop-and-resume versions
for p in ("P3", "P4"):
    yp, _ = tm.run_path(x, p)
    dd = (yp - paths[p]).abs().max().item()
    print(f"    max|{p}(independent) - {p}(stop-resume)| = {dd:.3e}")
    assert torch.allclose(yp, paths[p], atol=1e-5)

# ---- (b) P4 path vs. decoding only P3+P4 anchors
rngs = anchor_ranges(640, 640)
print("    anchor ranges (P3,P4,P5):", rngs)
assert [b - a for a, b in rngs] == [6400, 1600, 400]
y4 = paths["P4"]
p5_scores = y4[:, 4:, rngs[2][0]:rngs[2][1]]
print(f"(b) P4 path, P5-anchor block (F5=0): max sigmoid score = {p5_scores.max().item():.6f}, "
      f"#anchors with score>=0.001 = {(p5_scores.amax(1) >= 0.001).sum().item()} / {rngs[2][1]-rngs[2][0]}")
d_full = tm.postprocess(y4, (640, 640))[0]
d_p34 = tm.postprocess(y4, (640, 640), only_p3p4=True)[0]
print(f"    P4 post-NMS boxes: with P5 anchors {len(d_full['dets'])} (from P5: {(d_full['scale']==2).sum().item()}), "
      f"P3+P4 anchors only {len(d_p34['dets'])}")
d_fullpath = tm.postprocess(paths["Full"], (640, 640))[0]
print(f"    Full post-NMS boxes: {len(d_fullpath['dets'])} (from P3/P4/P5: "
      + "/".join(str((d_fullpath['scale'] == s).sum().item()) for s in range(3)) + ")")
# the P3+P4 anchor outputs of the P4 path equal those of the Full path (F3,F4 identical)
same = torch.allclose(paths["P4"][:, :, :rngs[1][1]], paths["Full"][:, :, :rngs[1][1]], atol=1e-5)
print("    P4-path P3/P4 anchor outputs == Full-path P3/P4 anchor outputs:", same)
assert same

# ---- (c) head parameter counts
heads = build_heads()
n3, n4 = n_params(heads["P3"]), n_params(heads["P4"])
print(f"(c) head params: P3={n3}, P4={n4}, total={n3+n4}")
assert n3 == 8449 and n4 == 16641
# head forward sanity
s = heads["P3"].to(dev)(paths["F3"]); s4 = heads["P4"].to(dev)(paths["F4"])
assert s.shape == (1,) and 0 <= s.item() <= 1 and s4.shape == (1,)

# zero tensors match real features
z = tm.zeros_for(1, paths["F3"]); assert z.shape == paths["F4"].shape and z.dtype == paths["F4"].dtype and z.device == paths["F4"].device
z = tm.zeros_for(2, paths["F3"]); assert z.shape == paths["F5"].shape
print("ALL TESTS PASSED")
