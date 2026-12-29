"""Write paper_tables/tab_boot_check.tex (P4 - Full, five seeds) from results/bootstrap_diagnostic.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def v(x):
    return f"{x:+.3f}".replace("-", "$-$")


d = json.loads((ROOT / "results" / "bootstrap_diagnostic.json").read_text(encoding="utf-8"))
lines = [r"\begin{tabular}{lccc}", r"\toprule",
         r"Seed & \makecell{101-point $\Delta$AP@0.5\\{}[95\% CI]} & \makecell{Resamples with a\\grid crossing (\%)} & "
         r"\makecell{Exact-area $\Delta$AP@0.5\\{}[95\% CI]} \\", r"\midrule"]
for s in ("42", "123", "456", "789", "1024"):
    r = d["seeds"][s]["P4-Full"]
    lines.append(f"{s} & {v(r['diff101_pts'])} [{v(r['ci101_lo_pts'])}, {v(r['ci101_hi_pts'])}] & "
                 f"{100 * r['cross_frac']:.1f} & "
                 f"{v(r['diff_exact_pts'])} [{v(r['ci_exact_lo_pts'])}, {v(r['ci_exact_hi_pts'])}] \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "paper_tables").mkdir(exist_ok=True)
(ROOT / "paper_tables" / "tab_boot_check.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
