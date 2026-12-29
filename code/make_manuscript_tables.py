"""Builds paper_tables/*.tex and paper_figures/* from results/ (no number is typed by hand).
Existing tables written by make_tables.py are copied verbatim; four tables that need a different layout for the
paper (per-seed zero-fill diagnostic, cross-seed statistics with scientific p-values, per-seed statistics,
selected thresholds, stage-consistency check) are rebuilt here from the JSON/CSV files."""
import csv, json, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'results'; OUT = ROOT / 'paper_tables'; FIG = ROOT / 'paper_figures'
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
SEEDS = [42, 123, 456, 789, 1024]
COPY = ['tab_main_results', 'tab_per_seed', 'tab_trans_vs_own', 'tab_threshold_grid', 'tab_ablation_exit',
        'tab_ablation_head', 'tab_ablation_weights', 'tab_scale_ap', 'tab_source_scale', 'tab_density',
        'tab_p4_vs_full_images', 'tab_alternatives', 'tab_profile', 'tab_gflops', 'tab_maxdet', 'tab_score_shift',
        'tab_crosscheck', 'tab_stage_share']
for n in COPY:
    shutil.copy(R / 'tables' / f'{n}.tex', OUT / f'{n}.tex')
for n in ['fig_pareto', 'fig_stage_share', 'fig_threshold_heatmap', 'fig_threshold_heatmap_fine', 'qualitative_seed42',
          'scores_cdf_test', 'scores_cdf_val']:
    if (R / 'figures' / f'{n}.pdf').exists():  # the qualitative figure needs the dataset (qualitative.py)
        shutil.copy(R / 'figures' / f'{n}.pdf', FIG / f'{n}.pdf')

# GT-share row of the size table: the copied row prints 0.0% for large objects; rebuild it with enough digits
_ap = (OUT / 'tab_scale_ap.tex').read_text()
_fr = json.load(open(R / 'analysis_scale_seed42_test.json'))['E6_gt_counts']['fractions']
_lines = _ap.split('\n')
_lines = [('GT share & %.1f\%% & %.1f\%% & %.3f\%% &  &  &  \\\\' % (100*_fr['S'], 100*_fr['M'], 100*_fr['L'])) if l.startswith('GT share') else l for l in _lines]
(OUT / 'tab_scale_ap.tex').write_text('\n'.join(_lines))


# tab_score_shift.tex has unescaped s_P3 / s_P4 names: wrap them in math mode
_t = (OUT / 'tab_score_shift.tex').read_text()
for _k in ('P3', 'P4'):
    _t = _t.replace('s_%s' % _k, '$s_{%s}$' % _k)
(OUT / 'tab_score_shift.tex').write_text(_t)

def pf(p):
    if p < 1e-16: return '$<10^{-16}$'
    if p < 1e-3: return '$%.1f\\times10^{%d}$' % (p / 10 ** np.floor(np.log10(p)), int(np.floor(np.log10(p))))
    return '%.3f' % p
def sg(x, d=2): return ('%+.*f' % (d, x)).replace('-', '$-$')
def nm(x, d=2): return ('%.*f' % (d, x)).replace('-', '$-$')
def esc(s): return s.replace('_', '\\_').replace(' - ', ' $-$ ')
NAMES = {'P3-Full': 'P3 $-$ Full', 'P4-Full': 'P4 $-$ Full', 'Adaptive_trans-P4': 'Adaptive (trans.) $-$ P4',
         'Adaptive_own-P4': 'Adaptive (own) $-$ P4', 'PostNMS_trans-P4': 'Post-NMS (trans.) $-$ P4',
         'PostNMS_own-P4': 'Post-NMS (own) $-$ P4', 'Adaptive_own-PostNMS_own': 'Adaptive (own) $-$ Post-NMS (own)'}

# --- cross-seed statistics
cs = json.load(open(R / 'stats_crossseed.json'))
L = [r'\begin{tabular}{lcccccc}', r'\toprule',
     r'Comparison (A $-$ B) & $\Delta$ latency (ms) & 95\% CI & $p$ & $\Delta$ mAP@0.5 (pts) & 95\% CI & $p$ \\', r'\midrule']
for k, nmk in NAMES.items():
    a = cs['latency_ms'][k]; b = cs['mAP50_pts'][k]
    L.append('%s & %s & [%s, %s] & %s & %s & [%s, %s] & %s \\\\' % (
        nmk, sg(a['mean']), sg(a['ci95'][0]), sg(a['ci95'][1]), pf(a['p']),
        sg(b['mean'], 3), sg(b['ci95'][0], 3), sg(b['ci95'][1], 3), pf(b['p'])))
L += [r'\bottomrule', r'\end{tabular}']
(OUT / 'tab_stats_crossseed_paper.tex').write_text('\n'.join(L) + '\n')

# --- per-seed statistics (all comparisons)
L = [r'\begin{tabular}{llcccc}', r'\toprule',
     r'Seed & Comparison (A $-$ B) & $\Delta$ latency ms [95\% CI] & paired $t$ $p$ & Wilcoxon $p$ & $\Delta$ mAP@0.5 pts [95\% CI] \\']
for s in SEEDS:
    d = json.load(open(R / f'stats_seed{s}.json'))
    L.append(r'\midrule')
    for k, nmk in NAMES.items():
        a = d['latency'][k]
        m = d['map'][k] if k in d['map'] else None
        mp = '%s [%s, %s]' % (sg(m['mAP50_diff_pts'], 3), sg(m['ci95_lo_pts'], 3), sg(m['ci95_hi_pts'], 3)) if m else ''
        L.append('%d & %s & %s [%s, %s] & %s & %s & %s \\\\' % (s, nmk, sg(a['mean_diff_ms'], 3), sg(a['ci95_lo'], 3),
                 sg(a['ci95_hi'], 3), pf(a['p_t']), pf(a['wilcoxon_p']), mp))
L += [r'\bottomrule', r'\end{tabular}']
(OUT / 'tab_stats_perseed_paper.tex').write_text('\n'.join(L) + '\n')

# --- zero-fill diagnostic per seed
L = [r'\begin{tabular}{ccccccc}', r'\toprule',
     r'Seed & \makecell{max P5 score\\(zero input)} & \makecell{P5 boxes surviving NMS\\(images with $\geq1$)} & \makecell{P4 = P3+P4-only\\decoding (images)} & \makecell{P4 boxes not\\in Full (/img)} & \makecell{Full boxes not\\in P4 (/img)} & \makecell{max $|\Delta|$ raw\\P3/P4 outputs} \\', r'\midrule']
for s in SEEDS:
    e = json.load(open(R / f'analysis_scale_seed{s}_test.json'))['E7_zero_fill']
    L.append('%d & %.5f & %d (%d) & %d / %d & %.1f & %.1f & %.1f \\\\' % (
        s, e['p5_max_score_P4mode']['max'], e['p5_boxes_surviving_nms_P4mode']['total'],
        e['p5_boxes_surviving_nms_P4mode']['images_with_any'], e['P4_identical_to_P3P4_anchor_only_decoding']['images_identical'],
        e['P4_identical_to_P3P4_anchor_only_decoding']['n_images'], e['boxes_P4_not_in_Full']['mean_per_image'],
        e['boxes_Full_not_in_P4']['mean_per_image'], e['raw_P3P4_anchor_block_maxabsdiff_P4_vs_Full']))
L += [r'\bottomrule', r'\end{tabular}']
(OUT / 'tab_zeropad_perseed.tex').write_text('\n'.join(L) + '\n')

# --- selected thresholds per seed (agreement controller)
L = [r'\begin{tabular}{llcccc}', r'\toprule',
     r'Seed & Policy & $(\tau_{P3},\tau_{P4})$ & \makecell{feasible grid\\points} & \makecell{val share P3/P4/Full (\%)} & \makecell{val $\Delta$mAP@0.5\\vs Full (pts)} \\', r'\midrule']
for s in SEEDS:
    d = json.load(open(R / f'select_seed{s}.json'))['agreement']
    for pol, lab in (('transferred', 'transferred'), ('own', 'own-seed')):
        x = d[pol]; sh = x['share']
        fc = 'n/a' if x['feasible_count'] < 0 else str(x['feasible_count'])
        if x.get('fallback_no_feasible_point'): fc += ' (fallback)'
        L.append('%d & %s & %.3f / %.3f & %s & %.1f / %.1f / %.1f & %s \\\\' % (
            s, lab, x['tau_p3'], x['tau_p4'], fc, 100 * sh['P3'], 100 * sh['P4'], 100 * sh['Full'], sg(x['delta_map50_pts'], 3)))
    L.append(r'\midrule' if s != SEEDS[-1] else '')
L += [r'\bottomrule', r'\end{tabular}']
(OUT / 'tab_selected_thresholds.tex').write_text('\n'.join(L) + '\n')

# --- stage-consistency table (from results/stage_consistency.csv, written by code/check_stage_consistency.py)
rows = list(csv.DictReader(open(R / 'stage_consistency.csv')))
L = [r'\begin{tabular}{llcccccc}', r'\toprule',
     r'Seed & Thr. & \makecell{P3/P4/Full\\share (\%)} & \makecell{measured\\adaptive (ms)} & \makecell{expected from\\routed fixed paths (ms)} & \makecell{excess\\(ms)} & \makecell{fixed P4\\(ms)} & \makecell{fixed Full\\(ms)} \\', r'\midrule']
for r in rows:
    f = lambda k: float(r[k])
    L.append('%s & %s & %.1f / %.1f / %.1f & %.2f & %.2f & %.2f & %.2f & %.2f \\\\' % (
        r['seed'], 'trans.' if r['mode'] == 'trans' else 'own', f('p3'), f('p4'), f('full'), f('measured'),
        f('expected_path_per_image'), f('excess_over_path'), f('fixed_P4'), f('fixed_Full')))
L += [r'\bottomrule', r'\end{tabular}']
(OUT / 'tab_stage_consistency.tex').write_text('\n'.join(L) + '\n')
# --- P4 rows at lower input resolution (tab_alternatives) and the bootstrap check table
for script in ('resolution_rows.py', 'make_boot_table.py'):
    subprocess.run([sys.executable, str(ROOT / 'code' / script)], check=True)

# --- typesetting of the paper: math-mode minus signs and upright P3/P4 subscripts
def retouch(name, pairs):
    f = OUT / f'{name}.tex'
    t = f.read_text()
    for a, b in pairs:
        t = re.sub(a, b, t)
    f.write_text(t)

minus = (r'& -(?=\d)', '& $-$')
upright = (r'(\\tau|s)_\{(P[34])\}', r'\1_{\\mathrm{\2}}')
for name in ('tab_crosscheck', 'tab_density'):
    retouch(name, [minus])
retouch('tab_threshold_grid', [minus, upright])
for name in ('tab_trans_vs_own', 'tab_selected_thresholds', 'tab_score_shift'):
    retouch(name, [upright])
print('ok', len(list(OUT.glob('*.tex'))), 'tables')
