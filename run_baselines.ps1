# run_baselines.ps1 — 阶段1 基线实验批量脚本
# 数据集 fmnist, alpha in {0.1, 0.5}, 策略 fedavg/fedprox/stc/poc, seeds 0/1/2, 100 轮
# 时间常数来自阶段1 校准: per_sample_time=1.84e-4 s/sample, median_bw_mb=0.65 MB/s
# 用法:
#   powershell -NoProfile -File run_baselines.ps1               # 默认 4 个并发进程
#   powershell -NoProfile -File run_baselines.ps1 -MaxParallel 2
param(
    [int]$MaxParallel = 4,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
New-Item -ItemType Directory -Force -Path "results" | Out-Null

# --- calibrated constants (D1.1) ---
$PerSampleTime = "0.000184"   # s/sample, median of 4 calibration runs on this laptop
$MedianBwMb    = "0.65"       # MB/s, median measured uplink (Cloudflare)

$Common = @(
    "run_experiment.py",
    "--dataset", "fmnist",
    "--epochs", "1",
    "--rounds", "100",
    "--num_clients", "100",
    "--per_round", "10",
    "--lr", "0.05",
    "--batch_size", "32",
    "--eval_every", "1",
    "--per_sample_time", $PerSampleTime,
    "--median_bw_mb", $MedianBwMb,
    "--speed_sigma", "0.6",
    "--bw_sigma", "0.8",
    "--slow_frac", "0.1",
    "--slow_factor", "0.1",
    "--num_threads", "4"
)

$Alphas = @("0.1", "0.5")
$Strategies = @("fedavg", "fedprox", "stc", "poc")
$Seeds = @("0", "1", "2")

$jobs = @()
$launched = 0
foreach ($alpha in $Alphas) {
    foreach ($strategy in $Strategies) {
        foreach ($seed in $Seeds) {
            $name = "fmnist_${strategy}_a${alpha}_s${seed}"
            $outDir = Join-Path "results" $name
            if (Test-Path (Join-Path $outDir "history.csv")) {
                Write-Host "skip (exists): $name"
                continue
            }
            $extra = @()
            if ($strategy -eq "fedprox") { $extra += @("--mu", "0.1") }
            if ($strategy -eq "stc")     { $extra += @("--keep_ratio", "0.1") }
            if ($strategy -eq "poc")     { $extra += @("--poc_candidates", "20") }

            while ((@($jobs | Where-Object { -not $_.HasExited })).Count -ge $MaxParallel) {
                Start-Sleep -Seconds 2
            }
            $argList = $Common + @("--strategy", $strategy, "--alpha", $alpha, "--seed", $seed) + $extra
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
    $_.Name -like "fmnist_*" -and (Test-Path (Join-Path $_.FullName "history.csv"))
}).Count
Write-Host "fmnist result directories with history.csv: $ok"
