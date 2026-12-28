# run_a4_fmnist.ps1 - A4 DeadlineFed budget sweep + environment ablations on FashionMNIST.
# All runs: fmnist, MLP, 400 rounds (sweep) / 200 rounds (ablations), eval_every=1, A3 constants
# (per_sample_time=0.000184), alpha=0.1, seeds 0..2, 6 parallel.
#
# Sweep  : deadline with time_budget tau in {1.5, 2, 4, 5} s -> results/a4_fmnist_sweep_tau<tau>_a0.1_s<seed>
#          tau=3.0 and the four baselines are REUSED from A3 (results/a3_fmnist_*_a0.1_s0..2, 400 rounds).
#          tau=8 is skipped on purpose: probes showed keep=1.0 (equivalent to dense) for tau >= 8.
# Ablations: 5 strategies x seeds 0..2 x 200 rounds under
#            bw0    (bw_sigma=0.0 : no bandwidth heterogeneity)
#            bw15   (bw_sigma=1.5 : strong bandwidth heterogeneity)
#            slow20 (slow_frac=0.2 : 20% slow clients)
#          -> results/a4_<setting>_fmnist_<strategy>_a0.1_s<seed>
#
# Usage: pwsh -NoProfile -File run_a4_fmnist.ps1 -Only all    # sweep | ablation | all
param(
    [string]$Only = "all",
    [int]$MaxParallel = 6,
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
    # prune finished jobs and count failures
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
    $null = $p.Handle   # Windows PowerShell 5.1: cache handle so ExitCode is readable after exit
    $script:jobs += $p
    $script:launched++
    Write-Host ("launched {0} (pid {1})" -f $name, $p.Id)
}

$Base = @(
    "run_experiment.py", "--dataset", "fmnist", "--epochs", "1",
    "--num_clients", "100", "--per_round", "10", "--lr", "0.05", "--batch_size", "32",
    "--per_sample_time", "0.000184", "--median_bw_mb", "0.65", "--speed_sigma", "0.6",
    "--slow_frac", "0.1", "--slow_factor", "0.1", "--num_threads", "4"
)

if ($Only -eq "all" -or $Only -eq "sweep") {
    foreach ($tau in @("1.5", "2", "4", "5")) {
        foreach ($seed in @("0", "1", "2")) {
            $name = "a4_fmnist_sweep_tau${tau}_a0.1_s${seed}"
            $hist = Join-Path (Join-Path "results" $name) "history.csv"
            if ((Test-Path $hist) -and (@(Get-Content $hist).Count -ge 402)) { Write-Host "skip (complete): $name"; continue }
            $a = $Base + @("--strategy", "deadline", "--alpha", "0.1", "--seed", $seed,
                            "--rounds", "400", "--eval_every", "1", "--time_budget", $tau, "--out_name", $name)
            Launch-Run $name $a
        }
    }
}

if ($Only -eq "all" -or $Only -eq "ablation") {
    $settings = @(
        @{ tag = "bw0";    extra = @("--bw_sigma", "0.0") },
        @{ tag = "bw15";   extra = @("--bw_sigma", "1.5") },
        @{ tag = "slow20"; extra = @("--slow_frac", "0.2") }
    )
    foreach ($st in $settings) {
        foreach ($strategy in @("fedavg", "fedprox", "stc", "poc", "deadline")) {
            foreach ($seed in @("0", "1", "2")) {
                $name = "a4_$($st.tag)_fmnist_${strategy}_a0.1_s${seed}"
                $hist = Join-Path (Join-Path "results" $name) "history.csv"
                if ((Test-Path $hist) -and (@(Get-Content $hist).Count -ge 202)) { Write-Host "skip (complete): $name"; continue }
                $extra = @()
                if ($strategy -eq "fedprox")  { $extra += @("--mu", "0.1") }
                if ($strategy -eq "stc")      { $extra += @("--keep_ratio", "0.1") }
                if ($strategy -eq "poc")      { $extra += @("--poc_candidates", "20") }
                if ($strategy -eq "deadline") { $extra += @("--time_budget", "3.0") }
                $a = $Base + @("--strategy", $strategy, "--alpha", "0.1", "--seed", $seed,
                               "--rounds", "200", "--eval_every", "1") + $st.extra + $extra + @("--out_name", $name)
                Launch-Run $name $a
            }
        }
    }
}

while (@($jobs | Where-Object { -not $_.HasExited }).Count -gt 0) { Start-Sleep -Seconds 5 }
foreach ($j in $jobs) {
    if ($j.ExitCode -ne 0) { $failed++; Write-Host ("FAILED pid {0} exit {1}" -f $j.Id, $j.ExitCode) }
}
Write-Host "A4 batch done: only=$Only launched=$launched failed=$failed"
