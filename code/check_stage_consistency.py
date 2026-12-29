"""Stage-consistency check: does each seed's measured adaptive latency agree with the latency expected from its
stage shares?  Two expectations are computed per seed and adaptive mode (transferred / own-seed):
 (a) 'path-based': sum_k share_k * mean latency of the fixed path k (P3, P4, Full) measured in the SAME interleaved
     test run on the SAME images (timing_seed{S}_test.csv).  This is a lower bound that ignores the controller
     overhead (confidence heads, sequential stage evaluation).
 (b) 'stage-cost-based': stage shares x per-stage costs measured on the validation split (timing_stages_seed{S}_val.csv):
     P3: A+h3+D3 ; P4: A+h3+B+h4+D4 ; Full: A+h3+B+h4+C+DF  (the same synthesis used for threshold selection).
Writes results/stage_consistency.csv and prints a table."""
import csv, json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1] / 'results'
SEEDS = [42, 123, 456, 789, 1024]
rows = []
for s in SEEDS:
    t = {}
    with open(R / f'timing_seed{s}_test.csv') as f:
        rd = csv.DictReader(f)
        for r in rd:
            for k, v in r.items():
                if k != 'image':
                    t.setdefault(k, []).append(float(v))
    t = {k: np.array(v) for k, v in t.items()}
    st = {}
    with open(R / f'timing_stages_seed{s}_val.csv') as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                if k != 'image':
                    st.setdefault(k, []).append(float(v))
    st = {k: float(np.mean(v)) for k, v in st.items()}
    cost = {0: st['A'] + st['h3'] + st['D3'],
            1: st['A'] + st['h3'] + st['B'] + st['h4'] + st['D4'],
            2: st['A'] + st['h3'] + st['B'] + st['h4'] + st['C'] + st['DF']}
    for mode in ('trans', 'own'):
        stage = t[f'stage_Adaptive_{mode}'].astype(int)
        meas = t[f'Adaptive_{mode}'].mean()
        share = [np.mean(stage == k) for k in (0, 1, 2)]
        path = {0: t['P3'], 1: t['P4'], 2: t['Full']}
        exp_a = sum(share[k] * path[k].mean() for k in range(3))  # same-image-agnostic path means
        exp_a_img = np.mean([path[k][i] for i, k in enumerate(stage)])  # per-image path latency of the routed stage
        exp_b = sum(share[k] * cost[k] for k in range(3))
        rows.append(dict(seed=s, mode=mode, p3=100*share[0], p4=100*share[1], full=100*share[2], measured=meas,
                         expected_path_mean=exp_a, expected_path_per_image=exp_a_img, expected_stage_cost_val=exp_b,
                         fixed_P4=t['P4'].mean(), fixed_Full=t['Full'].mean(),
                         excess_over_path=meas - exp_a_img, diff_vs_stage_cost=meas - exp_b))
out = R / 'stage_consistency.csv'
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
hdr = ['seed', 'mode', 'p3', 'p4', 'full', 'measured', 'expected_path_per_image', 'expected_stage_cost_val', 'excess_over_path', 'diff_vs_stage_cost', 'fixed_P4', 'fixed_Full']
print('\t'.join(hdr))
for r in rows:
    print('\t'.join(f'{r[h]:.2f}' if isinstance(r[h], float) else str(r[h]) for h in hdr))
m = np.mean([r['measured'] for r in rows]); 
print('mean abs(measured - stage-cost expectation) = %.3f ms' % np.mean([abs(r['diff_vs_stage_cost']) for r in rows]))
print('mean excess over path-based expectation = %.3f ms' % np.mean([r['excess_over_path'] for r in rows]))
