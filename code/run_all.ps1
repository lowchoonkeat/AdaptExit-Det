# Run the whole evaluation suite for seeds 42 123 456 789 1024 (resumable).
#   powershell -ExecutionPolicy Bypass -File code\run_all.ps1
#   powershell -ExecutionPolicy Bypass -File code\run_all.ps1 -Seeds 42,123
# Each step logs to logs\eval_<step>.log and writes logs\eval_<step>.done on success; a step with a .done marker is
# skipped (delete the marker to redo it).  The scripts themselves also skip outputs that already exist.
# IMPORTANT: run only when the GPU is otherwise idle (training finished): the latency steps need an unshared GPU.
param([int[]]$Seeds = @(42,123,456,789,1024), [int]$Passes = 3, [switch]$SkipE9Train)
$ErrorActionPreference = "Stop"
$REPO_ROOT = Split-Path -Parent $PSScriptRoot
$py = Join-Path $REPO_ROOT ".venv\Scripts\python.exe"
$code = Join-Path $REPO_ROOT "code"
$logs = Join-Path $REPO_ROOT "logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$S = $Seeds | ForEach-Object { "$_" }
$S3 = $S | Where-Object { @("42","123","456") -contains $_ }   # E9 latency runs (resolution / FP16): 3 seeds, accuracy caches use all 5

foreach ($sd in $Seeds) {
    if (-not (Test-Path (Join-Path $REPO_ROOT "runs\seed$sd\DONE"))) { throw "training of seed $sd not finished (runs\seed$sd\DONE missing)" }
}

function Invoke-Step($name, [string[]]$pyArgs) {
    $done = Join-Path $logs "eval_$name.done"
    if (Test-Path $done) { Write-Host "[skip] $name"; return }
    $log = Join-Path $logs "eval_$name.log"
    Write-Host "=== $name ===  $(Get-Date -Format s)"
    # native stderr (warnings) must not abort the script; only the exit code decides
    $ErrorActionPreference = "Continue"
    & $py @pyArgs *>> $log
    $code_ = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($code_ -ne 0) { throw "step $name failed (exit $code_); see $log" }
    "ok $(Get-Date -Format s)" | Set-Content $done
}

# --- 1. heads, caches, metric cross-check, validation stage latencies, thresholds
Invoke-Step "01_calibration"   (@("$code\run_calibration.py", "--seeds") + $S)
Invoke-Step "02_cache"         (@("$code\cache_predictions.py", "--split", "both", "--seeds") + $S)
Invoke-Step "03_crosscheck"    (@("$code\crosscheck_map.py", "--split", "both", "--seeds") + $S)
Invoke-Step "04_unit_tests"    @("$code\tests\test_metrics.py", "$REPO_ROOT\runs\seed$($Seeds[0])\cache_val.pkl")
Invoke-Step "05_stage_timing_val" (@("$code\time_inference.py", "--stages", "--split", "val", "--passes", "$Passes", "--seeds") + $S)
Invoke-Step "06_select"        (@("$code\select_thresholds.py", "--seeds") + $S)
# --- 2. latency protocol on test (needs thresholds), then analyses
Invoke-Step "07_timing_test"   (@("$code\time_inference.py", "--split", "test", "--passes", "$Passes", "--seeds") + $S)
Invoke-Step "08_analysis_scale"  (@("$code\analysis_scale.py", "--split", "test", "--seeds") + $S)
Invoke-Step "09_analysis_scores" (@("$code\analysis_scores.py", "--seeds") + $S)
Invoke-Step "10_ablations"     (@("$code\ablations.py", "--seeds") + $S)
Invoke-Step "11_stats"         (@("$code\stats.py", "--seeds") + $S)
Invoke-Step "12_qualitative"   @("$code\qualitative.py", "--seeds", "$($Seeds[0])")
Invoke-Step "13_profile"       @("$code\profile_paths.py", "--seeds", "$($Seeds[0])", "--n", "100")
# --- 3. alternatives (E9): resolution, FP16 (accuracy cache + latency), native no-P5 model
foreach ($sz in 512, 480, 416) {
    Invoke-Step "14_e9_img${sz}_cache" (@("$code\cache_predictions.py", "--split", "test", "--imgsz", "$sz", "--seeds") + $S)
    Invoke-Step "14_e9_img${sz}_time"  (@("$code\time_inference.py", "--split", "test", "--imgsz", "$sz", "--modes", "Full,P4", "--passes", "$Passes", "--seeds") + $S3)
}
Invoke-Step "15_e9_fp16_cache" (@("$code\cache_predictions.py", "--split", "test", "--fp16", "--seeds") + $S)
Invoke-Step "15_e9_fp16_time"  (@("$code\time_inference.py", "--split", "test", "--fp16", "--modes", "Full,P4", "--passes", "$Passes", "--seeds") + $S3)
if (-not $SkipE9Train) {
    $nop = @("42","123","456") | Where-Object { $S -contains $_ }
    Invoke-Step "16_e9_nop5" (@("$code\finetune_nop5.py", "--epochs", "20", "--passes", "$Passes", "--seeds") + $nop)
}
# --- 4. tables and figures
Invoke-Step "17_tables"        (@("$code\make_tables.py", "--seeds") + $S)
Write-Host "all evaluation steps finished"
