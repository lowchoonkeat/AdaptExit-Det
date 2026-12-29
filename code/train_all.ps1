# Sequentially train YOLOv8n for the 5 seeds (50 epochs each). Resumable: re-run to continue.
# A seed is skipped if runs\seed{S}\DONE exists (written by train.py after the final checkpoint is stripped);
# an unfinished run with last.pt is resumed by train.py.
$REPO_ROOT = Split-Path -Parent $PSScriptRoot
$py = Join-Path $REPO_ROOT ".venv\Scripts\python.exe"
foreach ($s in 42,123,456,789,1024) {
    $log = Join-Path $REPO_ROOT "logs\train_seed$s.log"
    if (Test-Path (Join-Path $REPO_ROOT "runs\seed$s\DONE")) { Write-Host "seed $s done, skipping"; continue }
    Write-Host "=== seed $s ==="
    & $py (Join-Path $REPO_ROOT "code\train.py") --seed $s --epochs 50 --name "seed$s" *>> $log
}
