# run_e1_equal_time.ps1 - E1 (P0): CIFAR-10 equal-WALL-CLOCK rerun under the clean evaluation protocol.
# Written 2026-12-25 (Stage 0 audit passed after the RNG-neutral evaluation fix in fedsim/simulator.py).
#
# Protocol (same as cifar_v2 except as noted): CIFAR-10, 100 clients, 10 per round, epochs=1, lr=0.05,
#   batch=32, per_sample_time=calibration/cifar_timing_a0.1_s0.json (0.0003459834), median_bw_mb=0.65,
#   speed_sigma=0.6, bw_sigma=0.8, slow_frac=0.1, slow_factor=0.1, num_threads=2 (2026-12-25 throughput benchmark: 10 procs x 2 threads = 0.47 rounds/s vs 6 x 4 = 0.40),
#   eval_every=1 (read-out every round), eval_rng_neutral=1 (clean RNG), tau=3 s, K=10 unchanged.
# Round caps (per strategy, generous so that every run covers the 2400 s deadline checkpoints AND,
# for the four non-deadline strategies, also reaches round 200 so the fixed-200-round end-of-run
# accuracy is read from the SAME protocol):
#   deadline 900, stc 200, fedavg 200, fedprox 200, poc 200.
# Output names: results\cifar_e1_<strategy>_a<alpha>_s<seed>  (additive; results\cifar_v2_* untouched).
# Resumable: a run is skipped only when history.csv has >= rounds+2 lines. Longest (deadline) runs are
# launched first so the parallel queue finishes as early as possible.
# 2026-12-25 throughput benchmark: 4 procs x 4 threads = 0.44 rounds/s; 6 x 4 = 0.40; 10 x 2 = 0.47
# -> E1 runs 10 processes x 2 torch threads (num_threads is a pure speed knob; it does not enter
# the modelled wall clock, which is computed from per_sample_time and profiles).
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File run_e1_equal_time.ps1 [-MaxParallel 10] [-Threads 2] [-Python python]
param(
    [int]$MaxParallel = 10,
    [int]$Threads = 2,
    [string]$Python = "python",
    [string]$Seeds = "0,1,2,3,4",
    [string]$Prefix = "cifar_e1"
)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
New-Item -ItemType Directory -Force -Path "results" | Out-Null
$inv = [System.Globalization.CultureInfo]::InvariantCulture
$cal = Get-Content "calibration\cifar_timing_a0.1_s0.json" -Raw | ConvertFrom-Json
$pst = ([double]$cal.per_sample_time_s).ToString("0.##########", $inv)

$Caps = [ordered]@{ deadline = 900; stc = 200; fedavg = 200; fedprox = 200; poc = 200 }

$jobs = @()
$launched = 0
$skipped = 0
$failed = 0
function Launch-Run([string]$name, [string[]]$argList) {
    $still = @()
    foreach ($j in $script:jobs) {
        if (-not $j.Proc.HasExited) { $still += $j }
        elseif ($j.Proc.ExitCode -ne 0) { $script:failed++; Write-Host ("FAILED {0} pid {1} exit {2}" -f $j.Name, $j.Proc.Id, $j.Proc.ExitCode) }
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
    foreach ($strategy in $Caps.Keys) {
        $rounds = $Caps[$strategy]
        foreach ($seed in ($Seeds -split ",")) {
            $seed = $seed.Trim()
            $name = "${Prefix}_${strategy}_a${al}_s${seed}"
            $hist = Join-Path (Join-Path "results" $name) "history.csv"
            if ((Test-Path $hist) -and (@(Get-Content $hist).Count -ge ($rounds + 2))) { Write-Host "skip (complete): $name"; $skipped++; continue }
            $a = @(
                "run_experiment.py", "--dataset", "cifar10", "--epochs", "1", "--rounds", "$rounds",
                "--num_clients", "100", "--per_round", "10", "--lr", "0.05", "--batch_size", "32",
                "--eval_every", "1", "--eval_rng_neutral", "1",
                "--per_sample_time", $pst, "--median_bw_mb", "0.65", "--speed_sigma", "0.6",
                "--bw_sigma", "0.8", "--slow_frac", "0.1", "--slow_factor", "0.1", "--num_threads", "$Threads",
                "--strategy", $strategy, "--alpha", $al, "--seed", $seed, "--out_name", $name
            )
            if ($strategy -eq "fedprox")  { $a += @("--mu", "0.1") }
            if ($strategy -eq "stc")      { $a += @("--keep_ratio", "0.1") }
            if ($strategy -eq "poc")      { $a += @("--poc_candidates", "20") }
            if ($strategy -eq "deadline") { $a += @("--time_budget", "3.0") }
            Launch-Run $name $a
        }
    }
}
while (@($jobs | Where-Object { $_.Proc -and -not $_.Proc.HasExited }).Count -gt 0) { Start-Sleep -Seconds 10 }
foreach ($j in $jobs) { if ($j.Proc.ExitCode -ne 0) { $failed++ } }
Write-Host ("E1 batch done: launched={0} skipped={1} failed={2}" -f $launched, $skipped, $failed)

# completeness + 2400 s coverage check
$rows = @()
foreach ($al in @("0.1", "0.5")) {
    foreach ($strategy in $Caps.Keys) {
        $rounds = $Caps[$strategy]
        foreach ($seed in ($Seeds -split ",")) {
            $seed = $seed.Trim()
            $name = "${Prefix}_${strategy}_a${al}_s${seed}"
            $hist = Join-Path (Join-Path "results" $name) "history.csv"
            $ok = $false; $last = $null; $r200 = $null
            if (Test-Path $hist) {
                $h = @(Get-Content $hist)
                if ($h.Count -ge ($rounds + 2)) { $ok = $true }
                $last = $h[$h.Count - 1]
                $r200 = if ($h.Count -ge 202) { $h[201] } else { "" }
            }
            $rows += [pscustomobject]@{ name = $name; complete = $ok; last_line = $last; round200_line = $r200 }
        }
    }
}
foreach ($r in $rows) {
    $wall = ""; $acc = ""
    if ($r.last_line) { $f = $r.last_line -split ","; $wall = $f[1]; $acc = $f[8] }
    $acc200 = ""
    if ($r.round200_line) { $f2 = $r.round200_line -split ","; $acc200 = $f2[8] }
    Write-Host ("{0} complete={1} final_wall={2} final_acc@cap={3} acc@round200={4}" -f $r.name, $r.complete, $wall, $acc, $acc200)
}
$rows | ForEach-Object { "{0}`t{1}`t{2}`t{3}" -f $_.name, $_.complete, $_.last_line, $_.round200_line } |
    Set-Content -Path "logs\e1_summary.tsv" -Encoding UTF8
Write-Host "E1 summary written to logs\e1_summary.tsv"


