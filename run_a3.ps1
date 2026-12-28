# run_a3.ps1 - A3 main experiment (pre-registered in outputs\A3_实验协议.md)
# fmnist, alpha in {0.1,0.5}, 5 strategies (fedavg/fedprox/stc/poc/deadline tau=3s),
# seeds 0..4 (5 paired seeds), 400 rounds, eval_every=1.
# Usage:
#   powershell -NoProfile -File run_a3.ps1
#   powershell -NoProfile -File run_a3.ps1 -MaxParallel 6
param(
    [int]$MaxParallel = 6,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
New-Item -ItemType Directory -Force -Path "results" | Out-Null

# calibrated constants (D1.1), identical for every strategy and seed
$Common = @(
    "run_experiment.py",
    "--dataset", "fmnist",
    "--epochs", "1",
    "--rounds", "400",
    "--num_clients", "100",
    "--per_round", "10",
    "--lr", "0.05",
    "--batch_size", "32",
    "--eval_every", "1",
    "--per_sample_time", "0.000184",
    "--median_bw_mb", "0.65",
    "--speed_sigma", "0.6",
    "--bw_sigma", "0.8",
    "--slow_frac", "0.1",
    "--slow_factor", "0.1",
    "--num_threads", "4"
)

$Alphas = @("0.1", "0.5")
$Strategies = @("fedavg", "fedprox", "stc", "poc", "deadline")
$Seeds = @("0", "1", "2", "3", "4")

$jobs = @()
$launched = 0
foreach ($alpha in $Alphas) {
    foreach ($strategy in $Strategies) {
        foreach ($seed in $Seeds) {
            $name = "a3_fmnist_${strategy}_a${alpha}_s${seed}"
            $outDir = Join-Path "results" $name
            $hist = Join-Path $outDir "history.csv"
            if (Test-Path $hist) {
                $lines = @(Get-Content $hist).Count
                if ($lines -ge 401) { Write-Host "skip (complete): $name"; continue }
            }
            $extra = @()
            if ($strategy -eq "fedprox")  { $extra += @("--mu", "0.1") }
            if ($strategy -eq "stc")      { $extra += @("--keep_ratio", "0.1") }
            if ($strategy -eq "poc")      { $extra += @("--poc_candidates", "20") }
            if ($strategy -eq "deadline") { $extra += @("--time_budget", "3.0") }

            while ((@($jobs | Where-Object { -not $_.HasExited })).Count -ge $MaxParallel) {
                Start-Sleep -Seconds 5
            }
            $argList = $Common + @("--strategy", $strategy, "--alpha", $alpha, "--seed", $seed) + $extra + @("--out_name", $name)
            $log = Join-Path "logs" "$name.log"
            $err = Join-Path "logs" "$name.err.log"
            $p = Start-Process -FilePath $Python -ArgumentList $argList -NoNewWindow -PassThru `
                               -RedirectStandardOutput $log -RedirectStandardError $err
            $jobs += $p
            $launched++
            Write-Host ("launched {0} (pid {1})" -f $name, $p.Id)
        }
    }
}
$jobs | ForEach-Object { $_.WaitForExit() }
Write-Host "all done: launched $launched runs"
$ok = @(Get-ChildItem "results" -Directory | Where-Object {
    $_.Name -like "a3_fmnist_*" -and (Test-Path (Join-Path $_.FullName "history.csv"))
}).Count
Write-Host "a3 result directories with history.csv: $ok"
