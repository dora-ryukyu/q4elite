<img src="assets/icon.svg" width="64" height="64" alt="q4elite">

# q4elite

**English** | [日本語](README.ja.md)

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
- **CLI, OpenAI-Compatible API & Android App**: Interactive REPL (`--chat`), local HTTP SSE server (`/v1/chat/completions`, `/v1/models`, `/health`), and a Gradle-free Android WebView APK (`app/`) running the engine in-process via JNI. *(Note: `app/` is a quick, rough prototype built for personal on-device testing and its UI is currently **Japanese-only**; the underlying engine, CLI, and HTTP API are language-agnostic.)*

---

## Model Sizes & Storage Requirements

| Artifact / File | Role & Residency | Size (`Qwen4-35B-A3B`) |
|---|---|---:|
| `Qwen/Qwen4-35B-A3B-FP8` (33 shards) | Upstream HF checkpoint (host PC only during conversion; can be deleted afterward) | **~60.2 GB** (`56.0 GiB`) |
| `qwen4_backbone.q4e` | **Required.** Dense layers, routers, shared experts, `lm_head` (pinned in RAM) | **~1.83 GB** (`1.70 GiB`, default `--dense-quant q4_0`) / **~2.55 GB** (`2.37 GiB`, `q8_0`) |
| `qwen4_experts.q4e` | **Required.** 10,240 routed MoE experts in HOBBIT 2+2-bit `Q4_0` (UFS `O_DIRECT` + S3-FIFO RAM/NPU cache) | **~18.12 GB** (`16.88 GiB`) |
| `qwen4_engram.q4e` | **Required.** Layer 1 PLE N-gram table (UFS `O_DIRECT` + 128 MB LRU) | **~21.76 GB** (`20.27 GiB`, default `Q8_ROW128`) / ~41.0 GB (`38.2 GiB`, `bf16`) |
| `qwen4_embed.q4e` | **Required.** Token embeddings (`248,320 × 2048`, `Q8_ROW`; UFS `O_DIRECT` + 16 MB cache) | **~0.51 GB** (`0.48 GiB`) |
| Tokenizer & config metadata | **Required.** `tiktoken.model`, `config.json`, `tokenizer_config.json`, `manifest.json` | **~4.8 MB** |
| **Total on Android device (required 4-file bundle)** | Minimum files needed to run inference | **~42.2–42.9 GB** (`39.3–40.0 GiB`) |
| `qwen4_backbone_q6.q4e` *(optional)* | Replaces `q8_0` backbone via `tools/make_q6_backbone.py` (saves ~571 MB vs `q8_0`) | **~1.98 GB** (`1.84 GiB`) |
| `qwen4_mtp.q4e` *(optional)* | Native MTP draft head via `tools/make_mtp_head.py` (for `--speculative-mtp`) | **+0.80 GB** (`+0.74 GiB`) |
| `dist/q4elite-chat.apk` *(optional)* | Standalone Android WebView APK (model weights are pushed separately, not bundled) | **~1.8 MB** |

- **Host PC peak disk space during conversion**: Expect **~103 GB (~96 GiB)** free disk while holding both the FP8 checkpoint and the `.q4e` output simultaneously (conversion itself streams tensor-by-tensor under **~2 GB** host RAM).
- **On-device RAM**: **12–16 GB RAM** is recommended (`qwen4_backbone.q4e` ~1.8–2.5 GB + Engram/embed caches + configurable `--expert-cache-mb`, e.g., `2048`–`6144` MB depending on available memory).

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
# Download checkpoint shards (~60.2 GB / 56.0 GiB)
python tools/q4e_quantizer/download_qwen4.py --out-dir models/Qwen4-35B-A3B-FP8

# Streaming convert to .q4e (~42.2-42.9 GB / 39.3-40.0 GiB total; runs under ~2 GB host RAM)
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

Or install `dist/q4elite-chat.apk` on your device — see [app/README.md](app/README.md) for APK installation, SELinux external storage fallback (`/sdcard/Android/data/com.q4elite.chat/files/model`), and UI controls. Note that the Android app is a quick, rough prototype built for personal testing and its UI is currently **Japanese-only** (the `q4elite` engine, CLI, and HTTP server are language-agnostic).

---

## Documentation

- [日本語 README](README.ja.md)
- [Architecture Specification](docs/ARCHITECTURE.md)
- [`.q4e` Binary Format v1 Specification](docs/Q4E_FORMAT.md)
- [Phase 9: Native MTP Self-Speculative Decoding](docs/PHASE9_MTP.md)
- [Android Chat APK Guide](app/README.md)

---

## License

Code in this repository is licensed under the [MIT License](LICENSE). Model weights (`Qwen/Qwen4-35B-A3B-FP8`) remain subject to their upstream license.
