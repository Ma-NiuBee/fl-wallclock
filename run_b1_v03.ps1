# run_b1_v03.ps1 - B1 (v0.3, 2026-12-27): extend FashionMNIST coverage past 2400 s.
#   (1) DeadlineFed main runs: a3_fmnist_deadline_a{0.1,0.5}_s{0..4} (400 rounds, final wall 1044-1176 s)
#       re-run with the SAME seed/arguments up to 900 rounds, so that the first 400 rounds reproduce the
#       original history.csv row-for-row (prefix check) and the final wall exceeds 2400 s.
#   (2) adapted Oort-style run oort_fmnist_a0.1_s1 (400 rounds, final wall 2180 s) extended to 480 rounds.
# IMPORTANT: --eval_rng_neutral 0 (legacy evaluation RNG), exactly the setting the original FMNIST runs
#   were produced with (pre 2026-12-25 fix; run_e2_oort_fmnist.ps1 uses the same flag), so the prefix matches.
# All protocol constants are identical to run_a3.ps1 / run_oort.ps1; only --rounds and output paths differ.
# Output: results_v03\<name> (results\ is never touched). Logs: logs\v03_<name>.log / .err.log.
param(
    [int]$MaxParallel = 11,
    [string]$Python = "python"
)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
New-Item -ItemType Directory -Force -Path "results_v03" | Out-Null

$Common = @(
    "run_experiment.py", "--dataset", "fmnist", "--epochs", "1",
    "--num_clients", "100", "--per_round", "10", "--lr", "0.05", "--batch_size", "32",
    "--eval_every", "1", "--eval_rng_neutral", "0",
    "--per_sample_time", "0.000184", "--median_bw_mb", "0.65", "--speed_sigma", "0.6",
    "--bw_sigma", "0.8", "--slow_frac", "0.1", "--slow_factor", "0.1"
)

$jobs = @()
$launched = 0; $skipped = 0; $failed = 0

function Launch-Run([string]$name, [string]$outName, [string[]]$argList) {
    $script:jobs = @($script:jobs | Where-Object { -not $_.Proc.HasExited })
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

# (1) DeadlineFed 10 runs, 900 rounds
foreach ($al in @("0.1", "0.5")) {
    foreach ($seed in @("0", "1", "2", "3", "4")) {
        $name = "v03_a3_fmnist_deadline_a${al}_s${seed}_r900"
        $outDir = Join-Path "results_v03" $name
        $hist = Join-Path $outDir "history.csv"
        if (Test-Path $hist) { Write-Host "skip (exists): $name"; $skipped++; continue }
        $a = $Common + @(
            "--num_threads", "4", "--strategy", "deadline", "--time_budget", "3.0",
            "--alpha", $al, "--seed", $seed, "--rounds", "900",
            "--out_dir", "results_v03", "--out_name", $name
        )
        Launch-Run $name $name $a
    }
}

# (2) Oort-style fmnist alpha=0.1 seed=1, 480 rounds
$name = "v03_oort_fmnist_a0.1_s1_r480"
$hist = Join-Path (Join-Path "results_v03" $name) "history.csv"
if (Test-Path $hist) { Write-Host "skip (exists): $name"; $skipped++ }
else {
    $a = $Common + @(
        "--num_threads", "2", "--strategy", "oort",
        "--alpha", "0.1", "--seed", "1", "--rounds", "480",
        "--out_dir", "results_v03", "--out_name", $name
    )
    Launch-Run $name $name $a
}

while (@($jobs | Where-Object { -not $_.Proc.HasExited }).Count -gt 0) { Start-Sleep -Seconds 10 }
foreach ($j in $jobs) { if ($j.Proc.ExitCode -ne 0) { $failed++; Write-Host ("FAILED {0} exit {1}" -f $j.Name, $j.Proc.ExitCode) } }
Write-Host ("B1 batch done: launched={0} skipped={1} failed={2}" -f $launched, $skipped, $failed)
