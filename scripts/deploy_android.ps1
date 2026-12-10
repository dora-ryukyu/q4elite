# Deploys q4elite (ARM64 Bionic binary), libq4e_htp_skel.so (Hexagon HTP v79 DSP skeleton),
# and optional converted .q4e model directory to an Android ARM64 (Snapdragon 8 Elite) device over ADB.

param(
    [string]$Serial = "",
    [string]$DeviceDir = "/data/local/tmp/q4elite",
    [string]$ModelDir = "models\qwen4_35b_a3b_q4e",
    [switch]$SkipModel
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$BinPath  = Join-Path $RepoRoot "build\android-arm64\q4elite"
$SkelPath = Join-Path $RepoRoot "build\android-arm64\libq4e_htp_skel.so"

if (-not (Test-Path $BinPath)) { throw "Missing $BinPath (run scripts\build_engine.ps1)" }

if (-not $Serial) {
    $line = (adb devices | Select-String "\bdevice$" | Select-Object -First 1)
    if (-not $line) { throw "No authorized ADB device connected." }
    $Serial = ($line.Line -split "\s+")[0]
}

Write-Host "Deploying to Android device (serial=$Serial) -> $DeviceDir"
adb -s $Serial shell "mkdir -p $DeviceDir"
adb -s $Serial push $BinPath "$DeviceDir/q4elite"
adb -s $Serial shell "chmod 755 $DeviceDir/q4elite"

if (Test-Path $SkelPath) {
    adb -s $Serial push $SkelPath "$DeviceDir/libq4e_htp_skel.so"
    adb -s $Serial shell "chmod 644 $DeviceDir/libq4e_htp_skel.so"
} else {
    Write-Warning "libq4e_htp_skel.so not found at $SkelPath (run scripts\build_npu_htp.ps1 for NPU offload)."
}

$ResolvedModel = Join-Path $RepoRoot $ModelDir
if (-not $SkipModel -and (Test-Path $ResolvedModel)) {
    Write-Host "Pushing .q4e bundle from $ResolvedModel (large files may take several minutes over USB)..."
    adb -s $Serial shell "mkdir -p $DeviceDir/model"
    Get-ChildItem $ResolvedModel -File | ForEach-Object {
        Write-Host ("  pushing {0} ({1:N2} MB)..." -f $_.Name, ($_.Length / 1MB))
        adb -s $Serial push $_.FullName "$DeviceDir/model/$($_.Name)"
    }
}

Write-Host "`nDeploy complete! Example commands on device:"
Write-Host "  # 1. NPU Hexagon HTP v79 self-test:"
Write-Host "  adb -s $Serial shell `"$DeviceDir/q4elite --test-npu`""
Write-Host "  # 2. Interactive Termux/ADB chat (Fiddler Hybrid NPU+CPU, 4GB S3-FIFO expert cache):"
Write-Host "  adb -s $Serial shell `"$DeviceDir/q4elite --model-dir $DeviceDir/model --backend hybrid --threads 6 --io-threads 4 --expert-cache-mb 4096 --chat`""
Write-Host "  # 3. OpenAI API server (localhost:8080):"
Write-Host "  adb -s $Serial shell `"$DeviceDir/q4elite --model-dir $DeviceDir/model --backend hybrid --threads 6 --serve 8080`""
