# run_oort.ps1 - ADDITIVE Oort-style selection baseline (2026-12-25).
# FashionMNIST, same protocol/constants as A3 (run_a3.ps1):
#   MLP, 100 clients, 10 per round, 400 rounds, epochs=1, lr=0.05, batch=32, eval_every=1,
#   per_sample_time=0.000184, median_bw_mb=0.65, speed_sigma=0.6, bw_sigma=0.8,
#   slow_frac=0.1, slow_factor=0.1.
# 2 alphas (0.1, 0.5) x seeds 0,1,2 = 6 runs -> results/oort_fmnist_a<alpha>_s<seed>
# Dense payloads (keep == 1), FedAvg aggregation. Resumable: complete history (>= 402 lines) is skipped.
# Existing A3 results are never touched (new out_name prefix "oort_").
#
# Usage: powershell -NoProfile -File run_oort.ps1 [-MaxParallel 2] [-Threads 4] [-Python python]
param(
    [int]$MaxParallel = 2,
    [int]$Threads = 2,
    [string]$Python = "python"
)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
New-Item -ItemType Directory -Force -Path "results" | Out-Null

$jobs = @()
$failed = 0
$launched = 0

function Launch-Run([string]$name, [string[]]$argList) {
    $still = @()
    foreach ($j in $script:jobs) {
        if (-not $j.HasExited) { $still += $j }
        elseif ($j.ExitCode -ne 0) { $script:failed++; Write-Host ("FAILED pid {0} exit {1}" -f $j.Id, $j.ExitCode) }
    }
    $script:jobs = $still
    while (@($script:jobs | Where-Object { -not $_.HasExited }).Count -ge $MaxParallel) { Start-Sleep -Seconds 5 }
    $log = Join-Path "logs" "$name.log"
    $err = Join-Path "logs" "$name.err.log"
    $p = Start-Process -FilePath $Python -ArgumentList $argList -NoNewWindow -PassThru `
                       -RedirectStandardOutput $log -RedirectStandardError $err
    $null = $p.Handle
    $script:jobs += $p
    $script:launched++
    Write-Host ("launched {0} (pid {1})" -f $name, $p.Id)
}

$Base = @(
    "run_experiment.py", "--dataset", "fmnist", "--epochs", "1",
    "--num_clients", "100", "--per_round", "10", "--lr", "0.05", "--batch_size", "32",
    "--per_sample_time", "0.000184", "--median_bw_mb", "0.65", "--speed_sigma", "0.6",
    "--bw_sigma", "0.8", "--slow_frac", "0.1", "--slow_factor", "0.1",
    "--num_threads", "$Threads", "--strategy", "oort"
)

foreach ($al in @("0.1", "0.5")) {
    foreach ($seed in @("0", "1", "2")) {
        $name = "oort_fmnist_a${al}_s${seed}"
        $hist = Join-Path (Join-Path "results" $name) "history.csv"
        if ((Test-Path $hist) -and (@(Get-Content $hist).Count -ge 402)) { Write-Host "skip (complete): $name"; continue }
        $a = $Base + @("--alpha", $al, "--seed", $seed, "--rounds", "400", "--eval_every", "1", "--out_name", $name)
        Launch-Run $name $a
    }
}

while (@($jobs | Where-Object { -not $_.HasExited }).Count -gt 0) { Start-Sleep -Seconds 5 }
foreach ($j in $jobs) {
    if ($j.ExitCode -ne 0) { $failed++; Write-Host ("FAILED pid {0} exit {1}" -f $j.Id, $j.ExitCode) }
}
Write-Host "Oort batch done: launched=$launched failed=$failed"
