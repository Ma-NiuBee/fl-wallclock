# run_a4_keepratio.ps1 - A4 keep_ratio ablation (stc, fmnist alpha=0.1, seeds 0-2, 200 rounds)
# keep_ratio in {0.01, 0.05, 0.25}; keep_ratio=0.1 already exists as a3_fmnist_stc_a0.1_s0..2 (rounds 0-200 identical).
param(
    [int]$MaxParallel = 6,
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
New-Item -ItemType Directory -Force -Path "results" | Out-Null

$Common = @(
    "run_experiment.py", "--dataset", "fmnist", "--strategy", "stc",
    "--epochs", "1", "--rounds", "200", "--num_clients", "100", "--per_round", "10",
    "--lr", "0.05", "--batch_size", "32", "--eval_every", "1",
    "--per_sample_time", "0.000184", "--median_bw_mb", "0.65",
    "--speed_sigma", "0.6", "--bw_sigma", "0.8", "--slow_frac", "0.1", "--slow_factor", "0.1",
    "--num_threads", "4", "--alpha", "0.1"
)
$jobs = @()
foreach ($q in @("0.01", "0.05", "0.25")) {
    foreach ($seed in @("0", "1", "2")) {
        $name = "a4_keep${q}_fmnist_stc_a0.1_s${seed}"
        $outDir = Join-Path "results" $name
        $hist = Join-Path $outDir "history.csv"
        if (Test-Path $hist) {
            $lines = @(Get-Content $hist).Count
            if ($lines -ge 201) { Write-Host "skip (complete): $name"; continue }
        }
        while ((@($jobs | Where-Object { -not $_.HasExited })).Count -ge $MaxParallel) { Start-Sleep -Seconds 5 }
        $argList = $Common + @("--keep_ratio", $q, "--seed", $seed, "--out_name", $name)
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
Write-Host "keep-ratio ablation done"
