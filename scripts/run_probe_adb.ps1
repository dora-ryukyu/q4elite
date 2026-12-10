# Deploys and executes build/android-arm64/probe_sd8elite on a USB-connected Android ARM64 (Snapdragon 8 Elite) device via ADB.
# Any extra arguments passed to this script are forwarded to probe_sd8elite (e.g., --quick, --mem-probe).

param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ProbeArgs
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$LocalBin = Join-Path $RepoRoot "build\android-arm64\probe_sd8elite"
$RemoteBin = "/data/local/tmp/probe_sd8elite"
$LogDir = Join-Path $RepoRoot "logs"

if (-not (Test-Path $LocalBin)) {
    Write-Host "Probe binary missing; running build_probe.ps1 first..."
    & (Join-Path $PSScriptRoot "build_probe.ps1")
}

$Adb = (Get-Command adb -ErrorAction SilentlyContinue).Source
if (-not $Adb) {
    throw "adb not found in PATH. Add Android platform-tools to PATH."
}

$DevicesRaw = & $Adb devices
$Online = $DevicesRaw | Where-Object { $_ -match "^\S+\s+device$" }
if (-not $Online) {
    Write-Host "No authorized ADB device detected. Current 'adb devices' output:" -ForegroundColor Yellow
    $DevicesRaw | ForEach-Object { Write-Host "  $_" }
    Write-Host @"

To run on an Android device:
  Option A (ADB): Enable Developer Options -> USB debugging (and 'USB debugging (Security settings)' on China HyperOS), connect USB, accept RSA prompt, then re-run:
      .\scripts\run_probe_adb.ps1
  Option B (Termux): Copy 'build\android-arm64\probe_sd8elite' to your phone (e.g. /sdcard/Download/), then inside Termux:
      cp /sdcard/Download/probe_sd8elite ~/probe_sd8elite && chmod +x ~/probe_sd8elite
      ~/probe_sd8elite --io-file ~/q4probe_io.tmp
"@
    exit 1
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogFile = Join-Path $LogDir "probe_adb_$Timestamp.txt"

Write-Host "Pushing $LocalBin -> $RemoteBin ..."
& $Adb push $LocalBin $RemoteBin
if ($LASTEXITCODE -ne 0) { throw "adb push failed" }

& $Adb shell chmod 755 $RemoteBin
if ($LASTEXITCODE -ne 0) { throw "adb chmod failed" }

$Forwarded = if ($ProbeArgs) { $ProbeArgs -join " " } else { "" }
$RemoteCmd = "$RemoteBin --io-file /data/local/tmp/q4probe_io.tmp $Forwarded"
Write-Host "Running: adb shell $RemoteCmd"
Write-Host "Saving output to: $LogFile`n"

& $Adb shell $RemoteCmd | Tee-Object -FilePath $LogFile
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Remote probe exited with code $LASTEXITCODE"
}
