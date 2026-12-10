# Builds Hexagon HTP v79 DSP FastRPC skeleton (libq4e_htp_skel.so), generates C stubs/headers via qaic,
# and executes the HVX 128B SIMD parity unit tests on hexagon-sim -mv79na_1 inside the Snapdragon toolchain container.

param(
    [string]$Image = "ghcr.io/snapdragon-toolchain/arm64-android:v0.8",
    [switch]$SkipSim
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot "build\generated") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot "build\android-arm64") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot "build\hexagon-sim") | Out-Null

$DockerCmd = @'
set -euo pipefail
SDK=/opt/hexagon/6.7.0.0
T=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin
QAIC=$SDK/ipc/fastrpc/qaic/bin/qaic
QURT_INC=$SDK/rtos/qurt/computev79/include
HEX_PIC_LIB=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/target/hexagon/lib/v79/G0/pic

echo "=== 1. Running qaic on engine/npu_htp_v79/q4e_htp.idl ==="
"$QAIC" -mdll \
  -I"$SDK/incs" -I"$SDK/incs/stddef" -I"$SDK/ipc/fastrpc/incs" \
  -o build/generated engine/npu_htp_v79/q4e_htp.idl

COMMON_FLAGS=(
  -mv79 -mhvx -mhvx-length=128B -G0 -O3 -fpic
  "-D__QAIC_HEADER_EXPORT=__attribute__((visibility(\"default\")))"
  "-D__QAIC_SKEL_EXPORT=__attribute__((visibility(\"default\")))"
  "-D__QAIC_IMPL_EXPORT=__attribute__((visibility(\"default\")))"
  -Ibuild/generated -Iengine/npu_htp_v79
  -I"$SDK/incs" -I"$SDK/incs/stddef" -I"$SDK/ipc/fastrpc/incs"
  -I"$QURT_INC/qurt" -I"$QURT_INC/posix" -I"$QURT_INC"
)

echo "=== 2. Compiling HVX 128B kernels + Hexagon v79 FastRPC skeleton ==="
"$T/hexagon-clang" "${COMMON_FLAGS[@]}" -Wall -Wextra -Werror -c engine/npu_htp_v79/hvx_kernels.c -o build/generated/hvx_kernels.o
"$T/hexagon-clang" "${COMMON_FLAGS[@]}" -Wall -Wextra -Werror -c engine/npu_htp_v79/q4e_htp_dsp.c -o build/generated/q4e_htp_dsp.o
"$T/hexagon-clang" "${COMMON_FLAGS[@]}" -Wno-unused-parameter -c build/generated/q4e_htp_skel.c -o build/generated/q4e_htp_skel.o

echo "=== 3. Linking build/android-arm64/libq4e_htp_skel.so ==="
"$T/hexagon-clang" -mv79 -G0 -fpic -shared -Wl,-Bsymbolic -Wl,-soname,libq4e_htp_skel.so \
  -L"$HEX_PIC_LIB" -Wl,--no-threads \
  -o build/android-arm64/libq4e_htp_skel.so \
  build/generated/hvx_kernels.o build/generated/q4e_htp_dsp.o build/generated/q4e_htp_skel.o \
  -lm -lc

echo "=== 4. Verifying Hexagon v79 ELF & exported FastRPC entry point ==="
"$T/hexagon-readelf" -h build/android-arm64/libq4e_htp_skel.so | grep -E "Class:|Machine:|Type:|Flags:"
"$T/hexagon-readelf" --dyn-syms build/android-arm64/libq4e_htp_skel.so | grep -E "q4e_htp_skel_handle_invoke|q4e_htp_" | head -n 15
ls -lh build/android-arm64/libq4e_htp_skel.so
'@

$SimCmd = @'
echo "=== 5. Running Hexagon v79 HVX 128B simulator unit tests ==="
"$T/hexagon-clang" -mv79 -mhvx -mhvx-length=128B -O3 -Wall -Wextra -Werror \
  -o build/hexagon-sim/test_hvx engine/npu_htp_v79/hvx_kernels.c engine/npu_htp_v79/test_hvx_sim.c -lm
"$T/hexagon-sim" -mv79na_1 build/hexagon-sim/test_hvx | tee build/hexagon-sim/sim_output.txt
grep -q "ALL HEXAGON v79 HVX SIMULATOR TESTS PASSED!" build/hexagon-sim/sim_output.txt
'@

$FullBash = if ($SkipSim) { $DockerCmd } else { $DockerCmd + "`n" + $SimCmd }
$FullBash = ($FullBash -replace "`r`n", "`n") + "`n"
$BuildSh = Join-Path $RepoRoot "build\generated\run_npu_build.sh"
[System.IO.File]::WriteAllText($BuildSh, $FullBash, (New-Object System.Text.UTF8Encoding $false))

docker run --rm --platform linux/amd64 -v "${RepoRoot}:/workspace" -w /workspace $Image bash build/generated/run_npu_build.sh
if ($LASTEXITCODE -ne 0) {
    throw "Hexagon HTP v79 build/sim verification failed with exit code $LASTEXITCODE"
}
