# Cross-compiles the q4elite C++20 engine and JNI library for Android ARM64 (Snapdragon 8 Elite / API 35).
# Pure Bionic binary (-static-libstdc++), zero Termux shared library dependencies.

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$OutDir   = Join-Path $RepoRoot "build\android-arm64"
$OutBin   = Join-Path $OutDir "q4elite"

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

$NdkDir = Resolve-AndroidNdk
$BinDir = Join-Path $NdkDir "toolchains\llvm\prebuilt\windows-x86_64\bin"
$ClangXX = Join-Path $BinDir "aarch64-linux-android35-clang++.cmd"
$Clang   = Join-Path $BinDir "aarch64-linux-android35-clang.cmd"
if (-not (Test-Path $ClangXX)) {
    $ClangXX = Join-Path $BinDir "aarch64-linux-android34-clang++.cmd"
    $Clang   = Join-Path $BinDir "aarch64-linux-android34-clang.cmd"
}

$StubC = Join-Path $RepoRoot "build\generated\q4e_htp_stub.c"
if (-not (Test-Path $StubC)) {
    throw "Missing $StubC (run scripts\build_npu_htp.ps1 first)."
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$GenInc  = Join-Path $RepoRoot "build\generated"
$HostInc = Join-Path $RepoRoot "engine\npu_htp_v79\host_inc"
$StubObj = Join-Path $OutDir "q4e_htp_stub.o"

Write-Host "Using NDK: $NdkDir"
Write-Host "Compiling FastRPC stub: $StubC"
& $Clang -O3 -fPIC -Wno-unused-parameter -I $GenInc -I $HostInc -c $StubC -o $StubObj
if ($LASTEXITCODE -ne 0) {
    throw "FastRPC stub compilation failed with exit code $LASTEXITCODE"
}

$CoreSources = @(
    (Join-Path $RepoRoot "engine\cpu_oryon\oryon_kernels.cpp"),
    (Join-Path $RepoRoot "engine\io_ufs\io_pool.cpp"),
    (Join-Path $RepoRoot "engine\io_ufs\engram_store.cpp"),
    (Join-Path $RepoRoot "engine\io_ufs\expert_cache.cpp"),
    (Join-Path $RepoRoot "engine\npu_htp_v79\cdsprpc_dl.cpp"),
    (Join-Path $RepoRoot "engine\npu_htp_v79\htp_backend.cpp"),
    (Join-Path $RepoRoot "engine\core\tiktoken_bpe.cpp"),
    (Join-Path $RepoRoot "engine\core\qwen4_model.cpp"),
    (Join-Path $RepoRoot "engine\core\http_server.cpp")
)

$Sources = $CoreSources + @(
    (Join-Path $RepoRoot "engine\core\main.cpp")
)

$CommonCxxFlags = @(
    "-std=c++20",
    "-O3",
    "-march=armv8.7-a+dotprod+i8mm+fp16+bf16",
    "-pthread",
    "-static-libstdc++",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-I", (Join-Path $RepoRoot "engine"),
    "-I", $GenInc,
    "-I", $HostInc
)

$CxxFlags = $CommonCxxFlags + @(
    "-o", $OutBin,
    $StubObj
) + $Sources + @("-ldl")

Write-Host "Building : $OutBin"
& $ClangXX @CxxFlags
if ($LASTEXITCODE -ne 0) {
    throw "Compilation failed with exit code $LASTEXITCODE"
}

$OutJni = Join-Path $OutDir "libq4elite_jni.so"
$JniSources = $CoreSources + @(
    (Join-Path $RepoRoot "engine\core\jni_bridge.cpp")
)
$JniFlags = $CommonCxxFlags + @(
    "-shared",
    "-fPIC",
    "-o", $OutJni,
    $StubObj
) + $JniSources + @("-ldl")

Write-Host "Building : $OutJni"
& $ClangXX @JniFlags
if ($LASTEXITCODE -ne 0) {
    throw "JNI shared library compilation failed with exit code $LASTEXITCODE"
}

$Info = Get-Item $OutBin
Write-Host ("Build succeeded: {0} ({1:N0} bytes)" -f $Info.FullName, $Info.Length)
$JniInfo = Get-Item $OutJni
Write-Host ("JNI lib built  : {0} ({1:N0} bytes)" -f $JniInfo.FullName, $JniInfo.Length)

$ReadElf = Join-Path $BinDir "llvm-readelf.exe"
if (Test-Path $ReadElf) {
    Write-Host "`nELF Dynamic Dependencies & Header Check:"
    & $ReadElf -h -d $OutBin | Select-String -Pattern "Machine:|Type:|NEEDED|SONAME"
}
