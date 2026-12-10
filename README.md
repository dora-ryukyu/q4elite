<img src="assets/icon.svg" width="64" height="64" alt="q4elite">

# q4elite

Architecture-native C++20 inference engine, `.q4e` streaming quantizer, Hexagon HTP v79 NPU backend, and standalone Android chat app for running **Qwen/Qwen4-35B-A3B** (text-only profile) locally on non-root Android smartphones.

---

## Highlights

- **Static Qwen4-35B-A3B Runtime**: Hard-coded 40-layer loop in C++20 (`engine/core/`), covering 30× Gated DeltaNet layers, 10× Qwen Sparse Attention layers, Layer 1 Engram (PLE N-gram), 4-stream Hyper-Connections, and 256-expert Top-8 MoE.
- **`.q4e` 4 KB-Aligned Format (`O_DIRECT`)**:
  - **HOBBIT bit-sliced 2+2 bit MoE experts** (`qwen4_experts.q4e`): Hot cached experts execute in full 4-bit (`Q4_0`), while low-weight cold cache misses can read only the base 2-bit slice (`--hobbit-thresh`) to cut UFS I/O in half.
  - **Zero-latency Engram SSD offload** (`qwen4_engram.q4e`): 16 hash bucket lookups per token are known before Layer 0 and prefetched asynchronously via parallel `pread64(O_DIRECT)` during Layers 0–1 alongside a 128 MB RAM LRU cache.
  - **Streaming low-RAM converter** (`tools/q4e_quantizer/`): Quantizes and repacks FP8/BF16 safetensors shards tensor-by-tensor under ~2 GB host RAM.
- **Fiddler-Style Hybrid NPU + CPU Execution**:
  - **Hexagon HTP v79** (`engine/npu_htp_v79/`): FastRPC Unsigned PD + 128B HVX kernels (`libq4e_htp_skel.so`) with 8 MB VTCM scratchpad and zero-copy `rpcmem` DMA-BUF slots, automatically falling back to CPU when CDSP Unsigned PD is unavailable.
  - **Oryon ARMv8.7-A CPU** (`engine/cpu_oryon/`): Hand-tuned NEON + `asimddp` (`SDOT`) + `i8mm` (`SMMLA`) + `fp16` kernels with Prime/Perf core affinity and hybrid spin-wait thread pool.
- **Out-of-Core MoE Scheduling**: Two-tier S3-FIFO expert cache (CDSP DMA-mapped hot tier + host RAM tier), bypass DMA slots for cold reads, Strata-style expert-centric prefill, Layer $L+1$ lookahead prefetch, and optional N-gram (`--speculative-ngram`) or native MTP (`--speculative-mtp`) speculative decoding.
- **CLI, OpenAI-Compatible API & Android App**: Interactive REPL (`--chat`), local HTTP SSE server (`/v1/chat/completions`, `/v1/models`, `/health`), and a Gradle-free Android WebView APK (`app/`) running the engine in-process via JNI.

---

## Hardware & SoC Compatibility

> **Note:** On-device verification has only been performed on **Xiaomi 15 Ultra** (Snapdragon 8 Elite / SM8750, 16 GB RAM, UFS 4.1, non-root). Behavior on other devices below is based on ISA and FastRPC/kernel constraints in the source code and has not been tested on hardware.

| Target Platform | Expected Support | Technical Notes |
|---|---|---|
| **Xiaomi 15 Ultra** (Snapdragon 8 Elite / SM8750, 16 GB) | **Verified** | Tested with both CLI (`--backend hybrid` / `cpu`) and JNI APK (`com.q4elite.chat`). |
| **Other Snapdragon 8 Elite (SM8750)** devices | **Should work as-is** (untested) | Shares Oryon 2+6 core layout, ARMv8.7-A (`dotprod+i8mm+fp16+bf16`), and Hexagon HTP v79 (8 MB VTCM). Requires ~43 GB free storage (UFS 4.0/4.1 recommended) and 12–16 GB RAM (lower `--expert-cache-mb` on 12 GB devices). Falls back to CPU automatically if the ROM blocks non-root CDSP Unsigned PD. |
| **Next-gen Snapdragon** (e.g., SM8850 / HTP v81) | **Likely compatible** (untested) | CPU target (`armv8.7-a+dotprod+i8mm+fp16+bf16`, 2+6 cores) is forward-compatible. If the DSP rejects the `-mv79` skeleton ELF, rebuild `libq4e_htp_skel.so` in `scripts/build_npu_htp.ps1` with `-mv81` (or it will fall back to CPU). |
| **Previous-gen Snapdragon** (8 Gen 3 / HTP v75, 8 Gen 2 / HTP v73) | **CPU works; NPU needs rebuild** (untested) | The prebuilt `-mv79` `libq4e_htp_skel.so` will be rejected by older DSPs and auto-fall back to CPU. `hvx_kernels.c` uses only HVX v68+ intrinsics (no HMX or v79-only ops) and `q4e_htp_dsp.c` falls back across `8MB -> 4MB -> 1MB -> heap` VTCM, so rebuilding `build_npu_htp.ps1` with `-mv75`/`-mv73` (and relaxing `-march` in `build_engine.ps1` if needed) can target older generations. |
| **Non-Qualcomm ARM64 Android** (Dimensity / Exynos / Tensor) | **CPU-only possible** (untested) | `libcdsprpc.so` is absent, so NPU is disabled (`--backend cpu` / auto-fallback). Requires ARM64 with `dotprod`, `i8mm`, `fp16` (no SVE required), sufficient RAM, and ~43 GB storage. |

---

## Repository Structure

```text
├── app/                        # Gradle-free Android WebView chat APK (Java + HTML/JS)
├── assets/                     # Project icon
├── docs/
│   ├── ARCHITECTURE.md         # Engine & hardware architecture specification
│   ├── PHASE9_MTP.md           # Native MTP self-speculative decoding notes & benchmarks
│   └── Q4E_FORMAT.md           # .q4e binary container & bit-sliced layout spec
├── engine/
│   ├── common/                 # Shared .q4e format structs (q4e_format.h)
│   ├── core/                   # 40-layer Qwen4 loop, BPE tokenizer, HTTP server, JNI bridge, CLI
│   ├── cpu_oryon/              # ARMv8.7-A NEON/SDOT/SMMLA kernels & affinity thread pool
│   ├── io_ufs/                 # O_DIRECT pread64 pool, Engram LRU, S3-FIFO + HOBBIT cache
│   └── npu_htp_v79/            # Hexagon HTP v79 FastRPC host backend & HVX 128B DSP skeleton
├── scripts/
│   ├── bench_mtp_device.sh     # On-device MTP A/B & verify benchmark runner
│   ├── build_apk.ps1           # Build & debug-sign dist/q4elite-chat.apk (no Gradle)
│   ├── build_engine.ps1        # Cross-compile q4elite CLI & libq4elite_jni.so
│   ├── build_gpu_bench.ps1     # Cross-compile Adreno OpenCL/Vulkan micro-benchmark
│   ├── build_hexagon_docker.ps1# Launch Snapdragon Toolchain Docker shell
│   ├── build_npu_htp.ps1       # Compile libq4e_htp_skel.so & run hexagon-sim tests
│   ├── build_probe.ps1         # Cross-compile Phase 0 hardware probe
│   ├── deploy_android.ps1      # Push binaries (and optional .q4e model) over ADB
│   └── run_probe_adb.ps1       # Run probe_sd8elite on an ADB-connected device
└── tools/
    ├── bench_adreno_gpu.cpp    # Adreno 830 OpenCL/Vulkan vs Oryon CPU micro-benchmark
    ├── make_mtp_head.py        # Pack checkpoint MTP head into qwen4_mtp.q4e
    ├── make_q6_backbone.py     # Repack Q8_0 backbone into smaller Q6_0 backbone
    ├── probe_sd8elite/         # Standalone Android ARM64 hardware probe
    ├── q4e_quantizer/          # HF downloader, streaming .q4e converter, validator & ADB pusher
    └── validate_mtp_head.py    # Structural & fidelity check for qwen4_mtp.q4e
```

---

## Quick Start

### Prerequisites

- **Model conversion**: Python 3.10+ with `numpy` (and `requests` for downloading).
- **Engine & probe build**: Android NDK (`28.2.13676358` or compatible API 34/35 NDK) on Windows (`ANDROID_NDK_HOME` or Android SDK default path).
- **Hexagon NPU skeleton build**: Docker Desktop with `ghcr.io/snapdragon-toolchain/arm64-android:v0.8` (optional if running CPU-only).
- **Android APK build**: Android SDK `build-tools` (e.g. `36.0.0`), `platforms/android-35`, JDK 11+, and `adb`.

### 1. Download & Convert `Qwen/Qwen4-35B-A3B-FP8`

```powershell
# Download checkpoint shards (~57 GB)
python tools/q4e_quantizer/download_qwen4.py --out-dir models/Qwen4-35B-A3B-FP8

# Streaming convert to .q4e (~43 GB total; runs under ~2 GB host RAM)
python tools/q4e_quantizer/convert_qwen4.py `
  --model-dir models/Qwen4-35B-A3B-FP8 `
  --out-dir models/qwen4_35b_a3b_q4e

# Optional: validate converted .q4e bundle against source shards
python tools/q4e_quantizer/validate_q4e_bundle.py `
  --raw-dir models/Qwen4-35B-A3B-FP8 `
  --q4e-dir models/qwen4_35b_a3b_q4e

# Optional: build Q6_0 smaller backbone or native MTP draft head
python tools/make_q6_backbone.py
python tools/make_mtp_head.py
```

### 2. Build NPU Skeleton, Engine & APK

```powershell
# 1. Build Hexagon HTP v79 DSP skeleton + run HVX simulator unit tests (Docker)
.\scripts\build_npu_htp.ps1

# 2. Build Android ARM64 CLI binary (q4elite) and JNI library (libq4elite_jni.so)
.\scripts\build_engine.ps1

# 3. Build standalone WebView chat APK (dist/q4elite-chat.apk)
.\scripts\build_apk.ps1
```

### 3. Deploy & Run on Android

```powershell
# Push q4elite and libq4e_htp_skel.so to /data/local/tmp/q4elite
.\scripts\deploy_android.ps1 -SkipModel

# Push large .q4e files resumably in 2 GiB chunks
python tools/q4e_quantizer/adb_push_resumable.py `
  --local models/qwen4_35b_a3b_q4e/qwen4_engram.q4e `
  --remote /data/local/tmp/q4elite/model/qwen4_engram.q4e
```

Run via `adb shell` (or Termux):

```sh
cd /data/local/tmp/q4elite

# NPU Hexagon HTP v79 self-test
./q4elite --test-npu

# Interactive CLI chat
./q4elite --model-dir ./model --backend hybrid --threads 6 --io-threads 4 --expert-cache-mb 2048 --chat

# OpenAI-compatible HTTP SSE server (http://127.0.0.1:8080)
./q4elite --model-dir ./model --backend hybrid --threads 6 --io-threads 4 --expert-cache-mb 2048 --serve 8080
```

Or install `dist/q4elite-chat.apk` on your device — see [app/README.md](app/README.md) for APK installation, SELinux external storage fallback (`/sdcard/Android/data/com.q4elite.chat/files/model`), and UI controls.

---

## Documentation

- [Architecture Specification](docs/ARCHITECTURE.md)
- [`.q4e` Binary Format v1 Specification](docs/Q4E_FORMAT.md)
- [Phase 9: Native MTP Self-Speculative Decoding](docs/PHASE9_MTP.md)
- [Android Chat APK Guide](app/README.md)

---

## License

Code in this repository is licensed under the [MIT License](LICENSE). Model weights (`Qwen/Qwen4-35B-A3B-FP8`) remain subject to their upstream license.
