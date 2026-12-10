# Cross-compiles tools/bench_adreno_gpu.cpp for Snapdragon 8 Elite (Adreno 830 OpenCL + Vulkan probe vs Oryon CPU).

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$OutDir   = Join-Path $RepoRoot "build\android-arm64"
$OutBin   = Join-Path $OutDir "bench_adreno_gpu"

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
    throw "Android NDK not found."
}

$NdkDir  = Resolve-AndroidNdk
$BinDir  = Join-Path $NdkDir "toolchains\llvm\prebuilt\windows-x86_64\bin"
$ClangXX = Join-Path $BinDir "aarch64-linux-android35-clang++.cmd"
if (-not (Test-Path $ClangXX)) {
    $ClangXX = Join-Path $BinDir "aarch64-linux-android34-clang++.cmd"
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$Sources = @(
    (Join-Path $RepoRoot "tools\bench_adreno_gpu.cpp"),
    (Join-Path $RepoRoot "engine\cpu_oryon\oryon_kernels.cpp")
)

$CxxFlags = @(
    "-std=c++20",
    "-O3",
    "-march=armv8.7-a+dotprod+i8mm+fp16+bf16",
    "-pthread",
    "-static-libstdc++",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-I", (Join-Path $RepoRoot "engine"),
    "-o", $OutBin
) + $Sources + @("-ldl")

Write-Host "Building : $OutBin"
& $ClangXX @CxxFlags
if ($LASTEXITCODE -ne 0) {
    throw "Compilation failed with exit code $LASTEXITCODE"
}

$Info = Get-Item $OutBin
Write-Host ("Build succeeded: {0} ({1:N0} bytes)" -f $Info.FullName, $Info.Length)
