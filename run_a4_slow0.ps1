# run_a4_slow0.ps1 - A4 ablation slow_frac=0.0 (no slow clients), fmnist alpha=0.1, seeds 0-2, 200 rounds
# 5 strategies x 3 seeds = 15 runs -> results/a4_slow0_fmnist_<strategy>_a0.1_s<seed>
param(
    [int]$MaxParallel = 6,
    [string]$Python = "python"
)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
New-Item -ItemType Directory -Force -Path "results" | Out-Null

$Base = @(
    "run_experiment.py", "--dataset", "fmnist", "--epochs", "1",
    "--num_clients", "100", "--per_round", "10", "--lr", "0.05", "--batch_size", "32",
    "--per_sample_time", "0.000184", "--median_bw_mb", "0.65", "--speed_sigma", "0.6",
    "--slow_frac", "0.0", "--slow_factor", "0.1", "--num_threads", "4", "--alpha", "0.1"
)
$jobs = @()
foreach ($strategy in @("fedavg", "fedprox", "stc", "poc", "deadline")) {
    foreach ($seed in @("0", "1", "2")) {
        $name = "a4_slow0_fmnist_${strategy}_a0.1_s${seed}"
        $outDir = Join-Path "results" $name
        $hist = Join-Path $outDir "history.csv"
        if (Test-Path $hist) {
            $lines = @(Get-Content $hist).Count
            if ($lines -ge 202) { Write-Host "skip (complete): $name"; continue }
        }
        $extra = @()
        if ($strategy -eq "fedprox")  { $extra += @("--mu", "0.1") }
        if ($strategy -eq "stc")      { $extra += @("--keep_ratio", "0.1") }
        if ($strategy -eq "poc")      { $extra += @("--poc_candidates", "20") }
        if ($strategy -eq "deadline") { $extra += @("--time_budget", "3.0") }
        while ((@($jobs | Where-Object { -not $_.HasExited })).Count -ge $MaxParallel) { Start-Sleep -Seconds 5 }
        $argList = $Base + @("--strategy", $strategy, "--seed", $seed, "--rounds", "200", "--eval_every", "1") + $extra + @("--out_name", $name)
        $log = Join-Path "logs" "$name.log"
        $err = Join-Path "logs" "$name.err.log"
        $p = Start-Process -FilePath $Python -ArgumentList $argList -NoNewWindow -PassThru `
                           -RedirectStandardOutput $log -RedirectStandardError $err
        $null = $p.Handle
        $jobs += $p
        Write-Host ("launched {0} (pid {1})" -f $name, $p.Id)
    }
}
$jobs | ForEach-Object { $_.WaitForExit() }
Write-Host "slow0 ablation done"
