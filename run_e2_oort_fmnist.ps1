# run_e2_oort_fmnist.ps1 - E2 (P1): complete the Oort-style baseline on FashionMNIST to 5 seeds.
# Written 2026-12-25. Extends the existing oort_fmnist_a{0.1,0.5}_s{0,1,2} runs with seeds 3 and 4
# (same protocol/constants as run_oort.ps1: MLP, 100 clients, 10 per round, 400 rounds, epochs=1,
#  lr=0.05, batch=32, eval_every=1, per_sample_time=0.000184, median_bw_mb=0.65, speed_sigma=0.6,
#  bw_sigma=0.8, slow_frac=0.1, slow_factor=0.1, dense payloads).
# IMPORTANT: --eval_rng_neutral 0 (legacy evaluation RNG) so that seeds 3-4 follow the SAME
# protocol as seeds 0-2, which were run before the 2026-12-25 Stage 0 RNG fix. With the fix
# (value 1) the seeds would still be valid random seeds, but the protocol would differ from 0-2.
# Output: results\oort_fmnist_a<alpha>_s3|s4 (the existing s0-s2 folders are never touched).
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File run_e2_oort_fmnist.ps1 [-MaxParallel 2]
param(
    [int]$MaxParallel = 2,
    [int]$Threads = 2,
    [string]$Python = "python"
)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path "logs" | Out-Null

$jobs = @()
$launched = 0; $skipped = 0; $failed = 0
function Launch-Run([string]$name, [string[]]$argList) {
    $still = @()
    foreach ($j in $script:jobs) {
        if (-not $j.Proc.HasExited) { $still += $j }
        elseif ($j.Proc.ExitCode -ne 0) { $script:failed++; Write-Host ("FAILED {0} exit {1}" -f $j.Name, $j.Proc.ExitCode) }
    }
    $script:jobs = $still
    while (@($script:jobs | Where-Object { -not $_.Proc.HasExited }).Count -ge $MaxParallel) { Start-Sleep -Seconds 5 }
    $log = Join-Path "logs" "$name.log"
    $err = Join-Path "logs" "$name.err.log"
    $p = Start-Process -FilePath $Python -ArgumentList $argList -NoNewWindow -PassThru `
                       -RedirectStandardOutput $log -RedirectStandardError $err
    $null = $p.Handle
    $script:jobs += [pscustomobject]@{ Name = $name; Proc = $p }
    $script:launched++
    Write-Host ("launched {0} (pid {1})" -f $name, $p.Id)
}

foreach ($al in @("0.1", "0.5")) {
    foreach ($seed in @("3", "4")) {
        $name = "oort_fmnist_a${al}_s${seed}"
        $hist = Join-Path (Join-Path "results" $name) "history.csv"
        if ((Test-Path $hist) -and (@(Get-Content $hist).Count -ge 402)) { Write-Host "skip (complete): $name"; $skipped++; continue }
        $a = @(
            "run_experiment.py", "--dataset", "fmnist", "--epochs", "1",
            "--num_clients", "100", "--per_round", "10", "--lr", "0.05", "--batch_size", "32",
            "--eval_every", "1", "--eval_rng_neutral", "0",
            "--per_sample_time", "0.000184", "--median_bw_mb", "0.65", "--speed_sigma", "0.6",
            "--bw_sigma", "0.8", "--slow_frac", "0.1", "--slow_factor", "0.1",
            "--num_threads", "$Threads", "--strategy", "oort",
            "--alpha", $al, "--seed", $seed, "--rounds", "400", "--out_name", $name
        )
        Launch-Run $name $a
    }
}
while (@($jobs | Where-Object { -not $_.Proc.HasExited }).Count -gt 0) { Start-Sleep -Seconds 5 }
foreach ($j in $jobs) { if ($j.Proc.ExitCode -ne 0) { $failed++ } }
Write-Host ("E2 batch done: launched={0} skipped={1} failed={2}" -f $launched, $skipped, $failed)
foreach ($al in @("0.1", "0.5")) { foreach ($seed in @("0","1","2","3","4")) {
    $hist = Join-Path (Join-Path "results" ("oort_fmnist_a${al}_s${seed}")) "history.csv"
    $n = if (Test-Path $hist) { @(Get-Content $hist).Count } else { 0 }
    Write-Host ("oort_fmnist_a{0}_s{1}: lines={2} complete={3}" -f $al, $seed, $n, ($n -ge 402))
} }
