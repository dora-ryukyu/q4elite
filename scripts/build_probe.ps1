# Cross-compiles tools/probe_sd8elite/probe_sd8elite.cpp for Android ARM64 (Snapdragon 8 Elite / API 35).
# Pure Bionic binary (-static-libstdc++), zero Termux shared library dependencies.

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$SrcFile  = Join-Path $RepoRoot "tools\probe_sd8elite\probe_sd8elite.cpp"
$OutDir   = Join-Path $RepoRoot "build\android-arm64"
$OutBin   = Join-Path $OutDir "probe_sd8elite"

function Resolve-AndroidNdk {
    if ($env:ANDROID_NDK_HOME -and (Test-Path $env:ANDROID_NDK_HOME)) {
        return $env:ANDROID_NDK_HOME
    }
    $sdkNdkRoot = Join-Path $env:LOCALAPPDATA "Android\Sdk\ndk"
    if (Test-Path $sdkNdkRoot) {
        $preferred = Join-Path $sdkNdkRoot "28.2.13676358"
        if (Test-Path $preferred) { return $preferred }
        $latest = Get-ChildItem $sdkNdkRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
        if ($latest) { return $latest.FullName }
    }
    throw "Android NDK not found. Set ANDROID_NDK_HOME or install via Android SDK Manager."
}

$NdkDir = Resolve-AndroidNdk
$BinDir = Join-Path $NdkDir "toolchains\llvm\prebuilt\windows-x86_64\bin"
$ClangXX = Join-Path $BinDir "aarch64-linux-android35-clang++.cmd"
if (-not (Test-Path $ClangXX)) {
    $ClangXX = Join-Path $BinDir "aarch64-linux-android34-clang++.cmd"
}
if (-not (Test-Path $ClangXX)) {
    throw "aarch64-linux-android35-clang++.cmd not found in $BinDir"
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# Explicitly DO NOT pass +sve or +sve2: Oryon Gen 2 (SD8 Elite) has NO SVE/SME.
$CxxFlags = @(
    "-std=c++20",
    "-O3",
    "-march=armv8.7-a+dotprod+i8mm+fp16+bf16",
    "-pthread",
    "-static-libstdc++",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-o", $OutBin,
    $SrcFile
)

Write-Host "Using NDK: $NdkDir"
Write-Host "Compiler : $ClangXX"
Write-Host "Building : $OutBin"

& $ClangXX @CxxFlags
if ($LASTEXITCODE -ne 0) {
    throw "Compilation failed with exit code $LASTEXITCODE"
}

$Info = Get-Item $OutBin
Write-Host ("Build succeeded: {0} ({1:N0} bytes)" -f $Info.FullName, $Info.Length)

$ReadElf = Join-Path $BinDir "llvm-readelf.exe"
if (Test-Path $ReadElf) {
    Write-Host "`nELF Dynamic Dependencies & Header Check:"
    & $ReadElf -h -d $OutBin | Select-String -Pattern "Machine:|Type:|NEEDED|SONAME"
}
