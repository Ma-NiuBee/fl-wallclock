# run_cifar_batch1.ps1 - CIFAR-10 first batch (A3 task 4 / A4 item 1, first alpha).
# cifar10, alpha=0.1, 5 strategies, seeds 0..2 (3 paired seeds), 200 rounds, eval_every=5.
# Same calibrated system constants as run_a3.ps1 so all strategies share one world.
# Usage: pwsh -NoProfile -File run_cifar_batch1.ps1 -MaxParallel 6
param(
    [int]$MaxParallel = 6,
    [string]$Python = "python"
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
New-Item -ItemType Directory -Force -Path "results" | Out-Null

$Common = @(
    "run_experiment.py",
    "--dataset", "cifar10",
    "--epochs", "1",
    "--rounds", "200",
    "--num_clients", "100",
    "--per_round", "10",
    "--lr", "0.05",
    "--batch_size", "32",
    "--eval_every", "5",
    "--per_sample_time", "0.000184",
    "--median_bw_mb", "0.65",
    "--speed_sigma", "0.6",
    "--bw_sigma", "0.8",
    "--slow_frac", "0.1",
    "--slow_factor", "0.1",
    "--num_threads", "4"
)

$Alpha = "0.1"
$Strategies = @("fedavg", "fedprox", "stc", "poc", "deadline")
$Seeds = @("0", "1", "2")

$jobs = @()
$launched = 0
foreach ($strategy in $Strategies) {
    foreach ($seed in $Seeds) {
        $name = "cifar_${strategy}_a${Alpha}_s${seed}"
        $outDir = Join-Path "results" $name
        $hist = Join-Path $outDir "history.csv"
        if (Test-Path $hist) {
            $lines = @(Get-Content $hist).Count
            if ($lines -ge 41) { Write-Host "skip (complete): $name"; continue }
        }
        $extra = @()
        if ($strategy -eq "fedprox")  { $extra += @("--mu", "0.1") }
        if ($strategy -eq "stc")      { $extra += @("--keep_ratio", "0.1") }
        if ($strategy -eq "poc")      { $extra += @("--poc_candidates", "20") }
        if ($strategy -eq "deadline") { $extra += @("--time_budget", "3.0") }

        while ((@($jobs | Where-Object { -not $_.HasExited })).Count -ge $MaxParallel) {
            Start-Sleep -Seconds 5
        }
        $argList = $Common + @("--strategy", $strategy, "--alpha", $Alpha, "--seed", $seed) + $extra + @("--out_name", $name)
        $log = Join-Path "logs" "$name.log"
        $err = Join-Path "logs" "$name.err.log"
        $p = Start-Process -FilePath $Python -ArgumentList $argList -NoNewWindow -PassThru `
                           -RedirectStandardOutput $log -RedirectStandardError $err
        $jobs += $p
        $launched++
        Write-Host ("launched {0} (pid {1})" -f $name, $p.Id)
    }
}
$jobs | ForEach-Object { $_.WaitForExit() }
Write-Host "all done: launched $launched runs"
$ok = @(Get-ChildItem "results" -Directory | Where-Object {
    $_.Name -like "cifar_*_a0.1_s*" -and (Test-Path (Join-Path $_.FullName "history.csv"))
}).Count
Write-Host "cifar result directories with history.csv: $ok"
