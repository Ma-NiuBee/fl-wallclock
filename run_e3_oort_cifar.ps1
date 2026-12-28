# run_e3_oort_cifar.ps1 - E3 (P1): Oort-style baseline on CIFAR-10 (deadline-aware baseline gap).
# Written 2026-12-25. Clean protocol: eval_every=1, eval_rng_neutral=1, tau=3 s is irrelevant to Oort.
# Step 1: pilot - Oort on CIFAR-10, alpha=0.1, seed=0, 20 rounds -> average modelled seconds/round.
# Step 2: cap = ceil(2400 / avg_round * 1.30) + 10  (30% margin for seed-to-seed pacer drift, min 25, max 520).
# Step 3: main runs - alpha in {0.1, 0.5} x seeds 0..4, strategy oort, rounds=cap, dense payloads.
# Same CIFAR constants as run_cifar_matrix.ps1 (per_sample_time from calibration json, median_bw_mb=0.65,
# speed_sigma=0.6, bw_sigma=0.8, slow_frac=0.1, slow_factor=0.1, num_threads=4, lr=0.05, batch=32, epochs=1).
# Outputs: results\e3_pilot_oort_cifar_a0.1_s0 (pilot), results\cifar_e3_oort_a<alpha>_s<seed> (main).
# Resumable: completed histories (>= rounds+2 lines) are skipped.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File run_e3_oort_cifar.ps1 [-MaxParallel 4]
param(
    [int]$MaxParallel = 4,
    [string]$Python = "python"
)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
New-Item -ItemType Directory -Force -Path "results" | Out-Null
$inv = [System.Globalization.CultureInfo]::InvariantCulture
$cal = Get-Content "calibration\cifar_timing_a0.1_s0.json" -Raw | ConvertFrom-Json
$pst = ([double]$cal.per_sample_time_s).ToString("0.##########", $inv)

function Common-Args([string]$al, [string]$seed, [int]$rounds) {
    return @(
        "run_experiment.py", "--dataset", "cifar10", "--epochs", "1", "--rounds", "$rounds",
        "--num_clients", "100", "--per_round", "10", "--lr", "0.05", "--batch_size", "32",
        "--eval_every", "1", "--eval_rng_neutral", "1",
        "--per_sample_time", $pst, "--median_bw_mb", "0.65", "--speed_sigma", "0.6",
        "--bw_sigma", "0.8", "--slow_frac", "0.1", "--slow_factor", "0.1", "--num_threads", "4",
        "--strategy", "oort", "--alpha", $al, "--seed", $seed
    )
}

# ---------- Step 1: pilot ----------
$pilot = "e3_pilot_oort_cifar_a0.1_s0"
$pilotHist = Join-Path (Join-Path "results" $pilot) "history.csv"
if (-not ((Test-Path $pilotHist) -and (@(Get-Content $pilotHist).Count -ge 22))) {
    Write-Host "launching pilot: $pilot"
    $pa = (Common-Args "0.1" "0" 20) + @("--out_name", $pilot)
    & $Python @pa *> "logs\e3_pilot.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "E3 pilot FAILED (exit $LASTEXITCODE)"; exit 1 }
} else { Write-Host "pilot already complete: $pilot" }
$rows = Import-Csv $pilotHist
$avg = [double]$rows[-1].wall_time_s / [double]$rows[-1].round
$cap = [int][math]::Ceiling(2400.0 / $avg * 1.30) + 10
if ($cap -lt 25) { $cap = 25 }
if ($cap -gt 520) { $cap = 520 }
Write-Host ("E3 pilot: avg modelled round = {0:n2} s -> cap = {1} rounds" -f $avg, $cap)
"pilot_avg_round_s={0}`ncap={1}" -f $avg, $cap | Set-Content "logs\e3_cap.txt" -Encoding UTF8

# ---------- Step 2: main runs ----------
$jobs = @(); $launched = 0; $skipped = 0; $failed = 0
foreach ($al in @("0.1", "0.5")) {
    foreach ($seed in @("0", "1", "2", "3", "4")) {
        $name = "cifar_e3_oort_a${al}_s${seed}"
        $hist = Join-Path (Join-Path "results" $name) "history.csv"
        if ((Test-Path $hist) -and (@(Get-Content $hist).Count -ge ($cap + 2))) { Write-Host "skip (complete): $name"; $skipped++; continue }
        $a = (Common-Args $al $seed $cap) + @("--out_name", $name)
        $log = Join-Path "logs" "$name.log"; $err = Join-Path "logs" "$name.err.log"
        $p = Start-Process -FilePath $Python -ArgumentList $a -NoNewWindow -PassThru `
                           -RedirectStandardOutput $log -RedirectStandardError $err
        $null = $p.Handle
        $jobs += [pscustomobject]@{ Name = $name; Proc = $p }
        $launched++
        Write-Host ("launched {0} (pid {1})" -f $name, $p.Id)
        while (@($jobs | Where-Object { -not $_.Proc.HasExited }).Count -ge $MaxParallel) { Start-Sleep -Seconds 10 }
    }
}
while (@($jobs | Where-Object { -not $_.Proc.HasExited }).Count -gt 0) { Start-Sleep -Seconds 10 }
foreach ($j in $jobs) { if ($j.Proc.ExitCode -ne 0) { $failed++; Write-Host ("FAILED {0} exit {1}" -f $j.Name, $j.Proc.ExitCode) } }
Write-Host ("E3 batch done: cap={0} launched={1} skipped={2} failed={3}" -f $cap, $launched, $skipped, $failed)

# ---------- Step 3: coverage report ----------
$out = @()
foreach ($al in @("0.1", "0.5")) { foreach ($seed in @("0", "1", "2", "3", "4")) {
    $name = "cifar_e3_oort_a${al}_s${seed}"
    $hist = Join-Path (Join-Path "results" $name) "history.csv"
    if (Test-Path $hist) {
        $h = @(Get-Content $hist)
        $last = $h[$h.Count - 1] -split ","
        $complete = ($h.Count -ge ($cap + 2)) -and ($h[$h.Count - 1] -ne "") -and ($last.Count -ge 9)
        $line = "{0}`tcomplete={1}`tfinal_wall={2}`tfinal_acc={3}`tlines={4}" -f $name, $complete, $last[1], $last[8], $h.Count
        $out += $line
    } else { $out += "$name`tmissing" }
} }
$out | ForEach-Object { Write-Host $_ }
$out | Set-Content "logs\e3_summary.txt" -Encoding UTF8
