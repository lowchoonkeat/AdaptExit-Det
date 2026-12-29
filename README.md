# AdaptExit-Det: fixed and adaptive intermediate exit in YOLOv8n on SKU-110K

Code, run logs, trained weights and result files for the paper
"Intermediate-Exit YOLOv8n for Dense Retail Detection on SKU-110K: A Comparative Study of Fixed and Adaptive Inference"
(IEEE Access, accepted).

The study compares, on the same trained detector per seed, full inference, fixed truncation at the P3 or P4 pyramid level,
an adaptive controller based on agreement with the full detector, and a gate based on post-NMS confidence
(YOLOv8n, single-class SKU-110K, five training seeds 42/123/456/789/1024, RTX 3060, batch size 1, FP32 eager PyTorch).
AdaptExit-Det is an evaluation framework, not a new detection algorithm.

## Requirements

* Python 3.11.9, packages pinned in `requirements.txt`. The environment of the study is recorded in `logs/env.txt`
  (Windows 11, PyTorch 2.14.1+cu130, Ultralytics 8.4.230, NVIDIA RTX 3060 12 GB).
* Quick verification: CPU only, no dataset.
* Full reproduction: CUDA GPU, the SKU-110K archive (about 12.2 GB download) and several GB of disk for the prediction caches.
* The `.ps1` scripts need Windows PowerShell; every step can also be run by hand with Python.

```bash
python -m venv .venv
# activate it, then
python -m pip install -r requirements.txt
```
For a CPU-only machine install `torch==2.14.1 torchvision==0.29.1` from the default index first and then the remaining lines
of `requirements.txt` (without the two `+cu130` pins and the extra index line).

All commands below are run from the repository root.

## Folder map

| path | contents |
|---|---|
| `code/` | data preparation, training, calibration, evaluation, statistics, table and figure scripts |
| `code/adaptexit/` | truncated inference, confidence heads, agreement targets, metrics, calibration |
| `code/tests/` | unit tests |
| `results/` | per-seed result files (JSON/CSV), validation grids, generated tables (`tables/`) and figures (`figures/`) |
| `paper_tables/` | the LaTeX table bodies as typeset in the paper |
| `logs/` | environment record, training, calibration and evaluation logs (UTF-8; local paths made relative) |
| `runs/` | per seed: `args.yaml`, `results.csv`, `calibration_log.json`, `calib_images.txt` |
| `weights/` | trained detectors, confidence heads, native two-scale models, `SHA256SUMS.txt` |
| `REFERENCE_AUDIT.md` | record of the reference verification |

## Quick verification (no training, no GPU, no dataset)

```bash
python code/verify_tables.py
```
The script copies `code/` and `results/` to a temporary directory, regenerates the tables there from the result files
(`make_tables.py`, `check_stage_consistency.py`, `make_fine_grid_figure.py`, `make_manuscript_tables.py`, which also runs
`resolution_rows.py` and `make_boot_table.py`) and compares
them with `results/tables/`, `results/stage_consistency.csv` and `paper_tables/`. It exits with code 0 if everything matches.
Use `--keep DIR` to keep the regenerated tables and figures. Four paper tables (GFLOPs, max_det, source scale, profile) use
shorter headers than the generated ones, so for them the numbers are compared, not the text.

Graphical abstract: `python code/make_ga.py`.

## Trained weights

```bash
python code/place_weights.py
```
verifies the checksums and copies the files to `runs/seed{S}/weights/best.pt`, `runs/seed{S}/heads.pt` and
`runs/seed{S}_nop5/weights/best.pt`, which is where the scripts look for them. With these you can skip training and calibration.
`*_nop5_best.pt` are the natively trained two-scale (no P5) models, available for seeds 42, 123 and 456.
Unit test with a released detector: `python code/tests/test_truncated.py weights/seed42_best.pt`.

Local paths and git metadata were removed from the released checkpoints; all tensors are unchanged.
The `.pt` files are Ultralytics / PyTorch checkpoints and contain pickled Python objects. Load them only from a
source you trust and check them against `weights/SHA256SUMS.txt`.

## Full reproduction

Run times are approximate, taken from the timestamps in the logs, on one RTX 3060.

### 1. Data

```bash
python code/prepare_sku110k.py      # resumable download, SHA-256, extraction, YOLO conversion, results/dataset_stats.json
```
Source: `http://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz` (SHA-256 in `logs/env.txt`).
Output goes to `data/SKU-110K/`; the script also rewrites `code/sku110k.yaml` with the local absolute path.
`code/download_parallel.sh` finishes a partly downloaded archive with parallel range requests (run it inside `data/`).
The dataset is not redistributed here; its own terms of use apply.

### 2. Training (about 1.4 h per seed)

Put `yolov8n.pt` in `weights/` (from `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt`,
SHA-256 in `logs/env.txt`).

```powershell
powershell -ExecutionPolicy Bypass -File code\train_all.ps1      # 5 seeds x 50 epochs, resumable
# or one seed:
python code/train.py --seed 42 --epochs 50 --name seed42
```
Do not run `place_weights.py` beforehand if you want to train from scratch (its `DONE` markers make training skip).

### 3. Calibration of the confidence heads (about 2 min for 5 seeds)

```bash
python code/run_calibration.py      # runs/seed{S}/heads.pt (512 training images, 3 epochs)
```

### 4. Evaluation

Latency steps need an otherwise idle GPU. `code\run_all.ps1` runs everything in order and is resumable
(`powershell -ExecutionPolicy Bypass -File code\run_all.ps1`; it expects the virtual environment in `.venv`).
The scripts skip outputs that already exist, and `results/` is shipped filled: pass `--force`, or move `results/`
away first (keeping it for comparison), to recompute. By hand:

| command | time | output |
|---|---|---|
| `python code/cache_predictions.py --split both` | 20 min | `runs/seed{S}/cache_{val,test}.pkl`, `results/cache_summary_*` |
| `python code/crosscheck_map.py --split both` | 13 min | `results/crosscheck_*` |
| `python code/tests/test_metrics.py runs/seed42/cache_val.pkl` | < 1 min | unit test |
| `python code/time_inference.py --stages --split val` | 7 min | `results/timing_stages_*` |
| `python code/select_thresholds.py` | 3 min | `results/val_grid_*`, `results/select_*` |
| `python code/time_inference.py --split test --passes 3` | 2 h 10 min | `results/timing_seed*_test.*` |
| `python code/analysis_scale.py --split test` | about 4.5 h as 3 parallel processes | `results/analysis_scale_*` |
| `python code/analysis_scores.py` | not logged | `results/scores_*`, score CDF figures |
| `python code/ablations.py` | not logged | `results/ablation_*` |
| `python code/stats.py` | not logged | `results/stats_*` |
| `python code/qualitative.py --seeds 42` | not logged | qualitative figure |
| `python code/profile_paths.py --seeds 42 --n 100` | 1 min | `results/profile_seed42.json`, `results/gflops.json` |
| `python code/cache_predictions.py --split test --imgsz 512` (also 480, 416, and `--fp16`) | not logged | `results/cache_summary_*` |
| `python code/time_inference.py --split test --imgsz 512 --modes Full,P4 --seeds 42 123 456` (also 480, 416, `--fp16`) | 1 h per setting | `results/timing_*` |
| `python code/finetune_nop5.py --seeds 42 123 456 --epochs 20` | 33 min training per seed, plus evaluation | `results/nop5_*` |
| `python code/check_stage_consistency.py` | < 1 min, CPU | `results/stage_consistency.csv` |
| `python code/bootstrap_diagnostic.py` (needs `stats.py` results and test caches; CPU, `--jobs` seeds in parallel) | not logged | `results/bootstrap_diagnostic.json`, `.csv` |
| `python code/deployment_counts.py` (needs test caches; CPU) | not logged | `results/deployment_counts.json` |

`bootstrap_diagnostic.py` and `deployment_counts.py` work on the cached predictions, which are not shipped, so the quick
verification only rebuilds the bootstrap table from the shipped `results/bootstrap_diagnostic.json`. The bootstrap script
asserts that its 101-point intervals equal those in `results/stats_seed{S}.json` (1,000 resamples).

Before `finetune_nop5.py`, create the reduced training list (three truncated JPEGs omitted):
```bash
python -c "s={'train_882.jpg','train_924.jpg','train_4222.jpg'}; l=open('data/SKU-110K/train.txt').read().split(); open('data/SKU-110K/train_nop5.txt','w').write(''.join(x+'\n' for x in l if x.split('/')[-1] not in s))"
```

### 5. Tables and figures

```bash
python code/make_tables.py               # results/tables/, results/figures/
python code/make_fine_grid_figure.py     # final layout of the fine-grid figure
python code/make_manuscript_tables.py    # paper_tables/, paper_figures/ (runs the next two scripts)
python code/resolution_rows.py           # P4 rows at 512/480/416 px in paper_tables/tab_alternatives.tex
python code/make_boot_table.py           # paper_tables/tab_boot_check.tex
python code/make_fig1_architecture.py    # paper_figures/fig1_architecture_r2.pdf
python code/make_ga.py                   # graphical abstract
```
`make_manuscript_tables.py` overwrites `paper_tables/` with its own layout for the four tables named above.

## Paper table / figure to script and result file

Scripts are in `code/`, result files in `results/`, table bodies in `paper_tables/`.

| paper item | script | result file(s) | table body / figure |
|---|---|---|---|
| Fig. 1 execution and decision flow | `make_fig1_architecture.py` | none (schematic) | |
| Table 1 related work, Table 2 head parameters | typed in the paper; head parameters are checked by `tests/test_truncated.py` | | |
| Table 3 GFLOPs | `profile_paths.py`, `make_tables.py` | `gflops.json` | `tab_gflops` |
| Table 4 max_det sensitivity | `cache_predictions.py`, `make_tables.py` | `cache_summary_seed*_test.json` | `tab_maxdet` |
| Table 5 main results | `stats.py`, `time_inference.py`, `make_tables.py` | `stats_seed*.json`, `timing_seed*_test.csv` | `tab_main_results` |
| Fig. 2 latency-accuracy trade-off | `make_tables.py` (also `make_ga.py`) | `stats_seed*.json` | `figures/fig_pareto` |
| Table 6 cross-seed statistics | `stats.py`, `make_manuscript_tables.py` | `stats_crossseed.json` | `tab_stats_crossseed_paper` |
| Table 7 zero-fill diagnostic | `analysis_scale.py`, `make_manuscript_tables.py` | `analysis_scale_seed*_test.json` | `tab_zeropad_perseed` |
| Table 8 source scale of detections | `analysis_scale.py` | `analysis_scale_seed*_test.json` | `tab_source_scale` |
| Table 9 AP by object size | `analysis_scale.py` | `analysis_scale_seed*_test.json` | `tab_scale_ap` |
| Table 10 density / difficulty quartiles | `analysis_scale.py` | `analysis_scale_seed*_test.json` | `tab_density` |
| Table 11 per-image P4 vs Full | `analysis_scale.py` | `analysis_scale_seed*_test.json` | `tab_p4_vs_full_images` |
| Table 12 profiling | `profile_paths.py` | `profile_seed42.json` | `tab_profile` |
| Table 13 resolution, FP16, native model | `cache_predictions.py`, `time_inference.py`, `finetune_nop5.py`, `resolution_rows.py` | `cache_summary_*`, `timing_*`, `nop5_*` | `tab_alternatives` |
| Table 14 threshold grid | `select_thresholds.py` | `val_grid_agreement_seed42.csv`, `select_seed42.json` | `tab_threshold_grid` |
| Fig. 3 fine validation grids | `make_fine_grid_figure.py` | `val_grid_agreement_seed*.csv`, `select_seed*.json` | `figures/fig_threshold_heatmap_fine` |
| Table 15, Fig. 4 stage shares | `make_tables.py` | `timing_seed*_test.csv` | `tab_stage_share`, `figures/fig_stage_share` |
| Table 16, Fig. 5 score distributions | `analysis_scores.py` (figure needs the caches) | `scores_quantiles.csv`, `scores_seed_shift.json` | `tab_score_shift`, `figures/scores_cdf_test` |
| Table 17 stage consistency | `check_stage_consistency.py` | `stage_consistency.csv` | `tab_stage_consistency` |
| Tables 18-20 ablations | `ablations.py` | `ablation_seed*.json`, `ablation_val_split.json` | `tab_ablation_exit`, `_head`, `_weights` |
| Fig. 6 qualitative examples | `qualitative.py` (needs dataset and caches) | `qualitative_seed*.json` | figure not included (shows dataset images) |
| Table 21 per-seed results | `make_tables.py` | `stats_seed*.json` | `tab_per_seed` |
| Table 22 per-seed statistics | `stats.py`, `make_manuscript_tables.py` | `stats_seed*.json` | `tab_stats_perseed_paper` |
| Table 23 bootstrap check of P4 - Full | `bootstrap_diagnostic.py`, `make_boot_table.py` | `bootstrap_diagnostic.json` (`.csv`) | `tab_boot_check` |
| Table 24 selected thresholds | `select_thresholds.py`, `make_manuscript_tables.py` | `select_seed*.json` | `tab_selected_thresholds` |
| Table 25 validator cross-check | `crosscheck_map.py` | `crosscheck_*.json` | `tab_crosscheck` |
| Detection counts at deployment thresholds (text) | `deployment_counts.py` | `deployment_counts.json` | |

## GPU clock lock

The latency runs were made with the SM clock locked at 1500 MHz. To do the same, use an administrator shell:

```powershell
nvidia-smi -lgc 1500,1500     # before time_inference.py
nvidia-smi -rgc               # after the run
```
`time_inference.py` also tries to start on-demand Windows tasks named `GPU-Lock` / `GPU-Unlock` if they exist on the machine;
no script creates them. Without them it prints a warning, leaves the clock unchanged and logs `NOT VERIFIED`.
`--no-lock-clock` skips the attempt.

## Known caveats

* **Truncated JPEGs.** Some SKU-110K images are truncated. The evaluation code reads them with a PIL fallback, so all 2,936
  test images are evaluated. The fine-tuning of the native two-scale model for seeds 123 and 456 omits three training images
  that the Ultralytics loader could not decode (seed 42 used the full list).
* **Native two-scale model.** It was trained for 3 seeds only and had 20 additional training epochs, so it is not a
  like-for-like comparison with truncation.
* **Reduced coverage.** Latency for lower resolution and FP16 was measured on seeds 42, 123 and 456 only.
* **Latency is hardware dependent.** Absolute times and the ranking of modes may differ on other GPUs, batch sizes or
  inference engines. Retraining on other hardware may also change accuracy slightly.
* **Scope.** One dataset (single-class SKU-110K), one detector size (YOLOv8n), one GPU, batch size 1, eager-mode FP32.

## Citation

No DOI is available yet.

```bibtex
@article{low2026intermediateexit,
  author  = {Low, Choon Keat and Lim, Fung Ji and Loo, Bee Wah and Pua, Bee Lian and Phoon, Gar Chi},
  title   = {Intermediate-Exit {YOLOv8n} for Dense Retail Detection on {SKU-110K}: A Comparative Study of Fixed and Adaptive Inference},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Accepted for publication}
}
```

## License

GNU AGPL-3.0 (see `LICENSE`). The code builds on [Ultralytics](https://github.com/ultralytics/ultralytics), which is AGPL-3.0.
