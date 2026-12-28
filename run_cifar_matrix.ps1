# run_cifar_matrix.ps1 - generic CIFAR-10 batch runner (A3 task 4 / A4).
# One alpha x 5 strategies x seeds 0..2, 200 rounds, eval_every=5, calibrated system constants.
# Resumable: a run is skipped only when its history.csv already has all rounds (rounds+1 data rows).
#
# Examples:
#   pwsh -NoProfile -File run_cifar_matrix.ps1 -Alpha 0.5 -Prefix cifar -PerSampleTime 0.000184
#   pwsh -NoProfile -File run_cifar_matrix.ps1 -Alpha 0.1 -Prefix cifar_v2 -PerSampleTime <calibrated>
param(
    [string]$Alpha = "0.5",
    [string]$Prefix = "cifar",
    [double]$PerSampleTime = 0.000184,
    [string]$Strategies = "fedavg,fedprox,stc,poc,deadline",
    [string]$Seeds = "0,1,2",
    [int]$Rounds = 200,
    [int]$EvalEvery = 5,
    [double]$TimeBudget = 3.0,
    [int]$MaxParallel = 6,
    [string]$Python = "python"
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
New-Item -ItemType Directory -Force -Path "results" | Out-Null
$inv = [System.Globalization.CultureInfo]::InvariantCulture
$pst = $PerSampleTime.ToString("0.##########", $inv)
$tb = $TimeBudget.ToString("0.######", $inv)

$Common = @(
    "run_experiment.py",
    "--dataset", "cifar10",
    "--epochs", "1",
    "--rounds", "$Rounds",
    "--num_clients", "100",
    "--per_round", "10",
    "--lr", "0.05",
    "--batch_size", "32",
    "--eval_every", "$EvalEvery",
    "--per_sample_time", $pst,
    "--median_bw_mb", "0.65",
    "--speed_sigma", "0.6",
    "--bw_sigma", "0.8",
    "--slow_frac", "0.1",
    "--slow_factor", "0.1",
    "--num_threads", "4"
)

$jobs = @()
$launched = 0
$skipped = 0
foreach ($strategy in ($Strategies -split ",")) {
    $strategy = $strategy.Trim()
    foreach ($seed in ($Seeds -split ",")) {
        $seed = $seed.Trim()
        $name = "${Prefix}_${strategy}_a${Alpha}_s${seed}"
        $outDir = Join-Path "results" $name
        $hist = Join-Path $outDir "history.csv"
        if (Test-Path $hist) {
            $lines = @(Get-Content $hist).Count
            if ($lines -ge ($Rounds + 2)) { Write-Host "skip (complete): $name"; $skipped++; continue }
        }
        $extra = @()
        if ($strategy -eq "fedprox")  { $extra += @("--mu", "0.1") }
        if ($strategy -eq "stc")      { $extra += @("--keep_ratio", "0.1") }
        if ($strategy -eq "poc")      { $extra += @("--poc_candidates", "20") }
        if ($strategy -eq "deadline") { $extra += @("--time_budget", $tb) }

        while ((@($jobs | Where-Object { -not $_.HasExited })).Count -ge $MaxParallel) {
            Start-Sleep -Seconds 5
        }
        $argList = $Common + @("--strategy", $strategy, "--alpha", "$Alpha", "--seed", $seed) + $extra + @("--out_name", $name)
        $log = Join-Path "logs" "$name.log"
        $err = Join-Path "logs" "$name.err.log"
        $p = Start-Process -FilePath $Python -ArgumentList $argList -NoNewWindow -PassThru `
                           -RedirectStandardOutput $log -RedirectStandardError $err
        $null = $p.Handle   # Windows PowerShell 5.1: cache handle so ExitCode is readable after exit
        $jobs += $p
        $launched++
        Write-Host ("launched {0} (pid {1})" -f $name, $p.Id)
    }
}
foreach ($p in $jobs) {
    $p.WaitForExit()
    if ($p.ExitCode -ne 0) { Write-Host ("FAILED pid {0} exit {1} - see logs" -f $p.Id, $p.ExitCode) }
}
Write-Host "all done: prefix=$Prefix alpha=$Alpha launched=$launched skipped=$skipped per_sample_time=$pst time_budget=$tb"

# completeness check for this prefix/alpha
$complete = 0; $total = 0
foreach ($strategy in ($Strategies -split ",")) {
    foreach ($seed in ($Seeds -split ",")) {
        $total++
        $hist = Join-Path (Join-Path "results" ("${Prefix}_" + $strategy.Trim() + "_a${Alpha}_s" + $seed.Trim())) "history.csv"
        if ((Test-Path $hist) -and (@(Get-Content $hist).Count -ge ($Rounds + 2))) { $complete++ }
    }
}
Write-Host "complete for ${Prefix}_a${Alpha}: $complete / $total"
