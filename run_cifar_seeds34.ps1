# run_cifar_seeds34.ps1 - Gate G1: extend CIFAR-10 v2 (calibrated constant) to seeds 3 and 4.
# 2 alphas x 5 strategies x seeds {3,4} = 20 runs, 200 rounds, eval_every=5.
# Resumable via run_cifar_matrix.ps1. At the end, writes 5-seed summaries to logs\summary_cifar_v2_a*_s5.txt.
param(
    [string]$Python = "python",
    [int]$MaxParallel = 6
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$t0 = Get-Date
Write-Host ("=== seeds 3,4 start {0} ===" -f $t0.ToString('yyyy-MM-dd HH:mm:ss'))
$cal = Get-Content "calibration\cifar_timing_a0.1_s0.json" -Raw | ConvertFrom-Json
$t = [double]$cal.per_sample_time_s
Write-Host ("per_sample_time from calibration json = {0}" -f $t.ToString("0.##########", [System.Globalization.CultureInfo]::InvariantCulture))
foreach ($al in @("0.1", "0.5")) {
    Write-Host ("`n=== CIFAR v2 seeds 3,4: alpha={0} ===" -f $al)
    & (Join-Path $Root "run_cifar_matrix.ps1") -Alpha $al -Seeds "3,4" -Prefix "cifar_v2" -PerSampleTime $t -MaxParallel $MaxParallel -Python $Python
}
Write-Host "`n=== 5-seed summaries (seeds 0..4) ==="
foreach ($al in @("0.1", "0.5")) {
    & $Python tools\summarize_cifar_batch.py --prefix cifar_v2 --alpha $al --seeds 0,1,2,3,4 |
        Tee-Object -FilePath ("logs\summary_cifar_v2_a{0}_s5.txt" -f $al)
}
$t1 = Get-Date
Write-Host ("`n=== seeds 3,4 finished {0} elapsed {1:n1} min ===" -f $t1.ToString('yyyy-MM-dd HH:mm:ss'), ($t1 - $t0).TotalMinutes)
