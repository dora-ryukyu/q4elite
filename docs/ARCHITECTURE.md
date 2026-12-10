# `q4elite` Architecture Specification

Dedicated, architecture-native inference engine and quantization pipeline for running **Qwen/Qwen4-35B-A3B** (text-only primary profile) at maximum speed on **Snapdragon 8 Elite (SM8750) Android devices (non-root, Termux / `adb shell` / APK; verified reference device: Xiaomi 15 Ultra / HyperOS)**.

---

## 1. Target Hardware & OS Profile: Snapdragon 8 Elite (SM8750, Non-Root; Reference: Xiaomi 15 Ultra)

| Subsystem | Hardware / OS Reality | Hard Design Constraints for `q4elite` |
|---|---|---|
| **SoC** | Qualcomm Snapdragon 8 Elite (SM8750, 3nm N3E) | Thermal envelope ~8–12 W sustained; minimize DRAM & NAND traffic |
| **CPU** | 2nd-gen Oryon: 2× Prime (up to 4.32 GHz) + 6× Perf (up to 3.53 GHz), 24 MB shared L2 (12 MB × 2) | **ARMv8.7-A** with `asimddp` (`SDOT`), `i8mm` (`SMMLA`), `fp16`, `bf16`. **NO SVE / SVE2 / SME** — never emit SVE instructions (`SIGILL`) |
| **NPU** | Hexagon Tensor Processor **HTP v79** (1024-bit HVX + HMX + **8 MB VTCM**) | 1. FastRPC 32-bit DSP VA window limited to **~3.5–4.0 GB** per session → requires sliding / ring-buffer `rpcmem` mapping.<br>2. Native fast quant formats: `Q4_0`, `IQ4_NL`, `MXFP4`, `Q8_0`.<br>3. **Non-root China HyperOS risk**: CDSP Unsigned PD (`DSPRPC_CONTROL_UNSIGNED_MODULE`) or `/dev/fastrpc-cdsp` may be restricted in non-root/app contexts → Phase 0 probe confirms exact access path (`Direct FastRPC` vs `QNN HTP` vs `Adreno 830` fallback) |
| **GPU** | Adreno 830 (3 slices, **12 MB GMEM**) | OpenCL / Vulkan fallback if NPU Unsigned PD is blocked on stock China HyperOS |
| **RAM** | 16 GB LPDDR5X-5300 (64-bit, **~76.8–84.8 GB/s** theoretical) | HyperOS (Android 15/16) consumes ~4.5–5.5 GB. Safe non-root budget before LMKD kill is **~9.5–10.5 GB** → **~8.0 GB ceiling for MoE experts** |
| **Storage** | UFS 4.1 (~3.3 GB/s seq read, **~62 MB/s / ~54K IOPS** 4KB random read) | **`io_uring` blocked** by Android 15/16 seccomp/SELinux → use **`O_DIRECT` + parallel `pread64` thread pool**. Bundle all expert weights into large 4KB-aligned sequential chunks |
| **Runtime Env** | Non-root Termux / `adb shell` | Pure Android NDK Bionic binary (`-static-libstdc++`), zero Termux shared library dependencies. **Never** add `/vendor/lib64` to `LD_LIBRARY_PATH` (breaks `libcdsprpc.so`); resolve via explicit `dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW)` |

---

## 2. Target Model Profile: `Qwen/Qwen4-35B-A3B` (Text-Only Focus)

Total checkpoint footprint is ~56.8B parameters across multimodal and speculative heads, of which Vision (~0.45B) and MTP (~2.0B) are detached in the initial text-only profile:

| Component | Exact Topology (`config.json`) | Parameter Count | Memory Placement & Access Pattern |
|---|---|---:|---|
| **Engram (PLE / N-gram)** | Layer 2, `ngram_size=3`, base 10M, 16 hash heads (8 bigram + 8 trigram) × width 128 + dilated 1D conv | **~20.5 B** | **UFS 4.1 SSD + 128 MB RAM LRU cache**. Only 16 rows queried per token; prefetched asynchronously during Layers 0–1 |
| **MoE Routed Experts** | 40 layers × 256 experts, `moe_intermediate_size=512`, `hidden_size=2048`, Top-8 routing | **32.21 B** (92.4% of core) | **Tiered Hot-RAM + UFS 4.1 SSD** (~17.1 GB in `Q4_0`, bit-sliced 2+2 bit on SSD) |
| **Gated DeltaNet (30 layers)** | 3 out of every 4 layers; `linear_num_key_heads=16`, `linear_num_value_heads=32`, `head_dim=128` | **~1.01 B** | **RAM + NPU/CPU resident**. Constant-size recurrent state: **60 MB (FP32) / 30 MB (FP16)** even at 1M ctx |
| **Qwen Sparse Attention (10 layers)** | Every 4th layer; `q=16`, `kv=2` (GQA 8:1), `head_dim=256`, MQA Indexer (`head_dim=128`), 4-token blocks × Top-512 | **~0.27 B** | **RAM + NPU resident**. Minimal KV cache (~80 MB @ 16K ctx in Q8) |
| **Shared Expert + Router + GR** | 1 shared expert (`d_ff=512`) + router (`2048→256`) + 4-stream rank-256 Gated Residual per layer | **~0.25 B** | **RAM + CPU/NPU resident**. Highest numerical sensitivity (`Q8_0` / `FP16`) |
| **Token Embedding / LM Head** | `vocab_size=248,320 × 2048` (untied) | **0.51 B + 0.51 B** | `token_embd` on SSD (`Q8_0`) + 16 MB hot-token RAM cache; `lm_head` resident (`Q4_0`/`Q6_K`) |

---

## 3. Core Architecture & Out-of-Core MoE Techniques

Instead of generic graph interpreters (`llama.cpp`), `q4elite` hard-codes the static 40-layer Qwen4 topology in C++20 templates and unifies specialized mobile hardware paths with SOTA out-of-core MoE scheduling (Strata, HOBBIT, FlashMoE, AdapMoE, Fiddler, S3-FIFO):

### 3.1 Engram (N-gram) Zero-Latency SSD Offload
- **Lossless per-row quantization**: Avoids the 256-element superblock KLD penalty on 128-wide Engram rows. Each row is stored as exact 128-element `Q8_0` (~21.1 GB) or `BF16` (~41.0 GB) aligned on UFS 4.1 (`qwen4_engram.q4e`). Random 4KB read latency is identical between Q4 and Q8/BF16.
- **Zero-stall prefetch**: Exact 16 hash bucket indices (multiplicative-XOR over normalized tokenizer IDs) depend solely on the input token IDs and are known **before Layer 0 begins**. A 128 MB Zipf RAM LRU cache intercepts frequent n-grams; cache misses launch parallel `pread64(O_DIRECT)` reads immediately, completing within the ~1.5–3.0 ms window while Layers 0 and 1 execute.
- **Batched prefill deduplication**: For prompts of length $N$, all $16N$ row offsets are computed upfront, deduplicated, sorted by disk offset, and loaded in parallel batches.

### 3.2 Strata-Style Expert-Centric Prefill Scheduling
- Naive token-by-token prefill would fetch the same cold experts repeatedly across layers.
- For each MoE layer during prefill:
  1. Compute router logits for all $N$ prompt tokens simultaneously.
  2. Invert routing table into `expert_id → [token_indices]`.
  3. Execute **all cached experts first** on Hexagon HTP v79 (or Adreno/CPU).
  4. Stream each required cold expert **exactly once** from UFS 4.1 in ascending file-offset order (`O_DIRECT`), process all tokens routed to it via batched GEMM, and discard directly via Bypass DMA slots without polluting the hot cache.

### 3.3 HOBBIT Bit-Sliced Mixed-Precision Cache-Miss Substitution (`Q4` Primary)
- Standard Q4 expert size (`3 × 2048 × 512`) ≈ **1.67 MB** (or **1,712,128 B = 418 × 4KB** aligned).
- Each expert on UFS 4.1 is packed contiguously in **two consecutive 4KB-aligned slices**:
  - **Slice 0 (Base 2-bit)**: ~860 KB (`210 × 4KB`) — sufficient for low-weight auxiliary experts.
  - **Slice 1 (Refinement 2-bit)**: ~852 KB (`208 × 4KB`) — reconstructs full 4-bit `Q4` fidelity when concatenated with Slice 0.
- **Decode Cache-Miss Rule**:
  - Hot resident experts in RAM/DMA cache stay in full **4-bit (`Q4_0` / `IQ4_NL`)**.
  - On a cache miss during decode, inspect normalized Top-8 router probability $w_i$:
    - High-contribution experts ($w_i \ge \tau$ or top-2 rank): read `Slice 0 + Slice 1` (1.71 MB).
    - Low-contribution tail experts ($w_i < \tau$): read `Slice 0` only (0.86 MB, **50% less UFS I/O**).
  - *Note*: Phase 4 will also benchmark a full-RAM 2-bit Hadamard (SpinQuant) profile against this tiered Q4 baseline.

### 3.4 S3-FIFO + TinyLFU Admission + Bypass Slots + AdapMoE Layer Budgets
- Naive LRU thrashes under transformer layer sweeps. `q4elite` uses **S3-FIFO**:
  - **Main Queue (85% of expert budget)**: resident hot experts.
  - **Probation Queue (15%)**: newly promoted candidates; promoted to Main only on reuse within probation (filtering one-hit-wonders with W-TinyLFU frequency counters).
  - **Fixed Streaming Bypass DMA Slots (e.g., 16 slots per worker)**: cold cache-miss reads land in pre-pinned `rpcmem` DMA buffers and never evict hot Main experts.
- **AdapMoE DP Layer Allocation**: Calibration over representative coding/Japanese/English traces extracts per-layer routing entropy. Dynamic programming allocates more RAM expert slots to high-entropy layers and fewer to concentrated layers within the ~8.0 GB total expert budget.

### 3.5 Multi-Layer-Ahead Speculative Expert Prefetching
- Layer $L+1$'s router weights (`2048 × 256`, ~1 MB) are always RAM/L2 resident.
- Applying Layer $L+1$'s router early onto Layer $L$'s post-attention / pre-MoE residual stream takes ~0.02 ms on Oryon CPU and predicts Top-8 experts for Layer $L+1$ with high overlap, launching `pread64(O_DIRECT)` into Bypass DMA slots while Layer $L$'s MoE executes on HTP v79.

### 3.6 Fiddler-Style Heterogeneous NPU + CPU Execution
- **Hexagon HTP v79 (NPU)**: Executes dense `MUL_MAT` (GDN/QSA projections, LM Head + Top-K, Shared Experts) and **cache-hit Routed Experts** using **8 MB VTCM** double-buffered DMA and Fused SwiGLU super-kernels (`gate + up + SiLU*mul + down + weighted add` inside VTCM, avoiding LPDDR5X round-trips).
- **Oryon Gen 2 (CPU)**:
  - Runs Gated DeltaNet recurrent state updates (2 MB/layer fits cleanly inside the **12 MB L2 cache**), 4-stream Gated Residual mixing, Router Top-8 selection, and Engram hashing/lookup using hand-tuned NEON + `i8mm` + `asimddp` kernels.
  - Concurrently executes 1–2 RAM-resident (not currently HTP-VA-mapped) or late-arriving experts by transferring only the 4 KB activation vector (`hidden_size=2048` in FP16), hiding FastRPC VA remapping or synchronization overhead.

### 3.7 Batch-Native Core for Future Speculative Decoding
- Core tensor kernels accept `batch = 1..8` natively so Phase 4 can enable **0-RAM Prompt-Lookup / N-gram speculative verification** or detached **MTP drafting**, amortizing cold expert SSD reads over 3–4 verified tokens per step.

---

## 4. Implementation Overview

- **Phase 0**: Standalone NDK hardware probe (`tools/probe_sd8elite`) to empirically measure on target hardware:
  - FastRPC `/dev/fastrpc-cdsp` permissions, Hexagon `ARCH_VER`, `VTCM`, and **Unsigned PD** support on non-root Android vs QNN HTP vs Adreno OpenCL.
  - `rpcmem` DMA-BUF allocation limit and OS LMKD safe RAM ceiling.
  - UFS 4.1 `O_DIRECT` parallel `pread64` latencies (16×4KB Engram simulation, 1.71 MB & 0.86 MB Cold Expert streaming) + safe `fork()`ed `io_uring_setup` check.
  - Oryon CPU LPDDR5X bandwidth and `Q4_0`-like `SDOT` expert GEMV speed.
- **Phase 1**: Streaming tensor-by-tensor quantizer & repacker (`tools/q4e_quantizer`, running under 2 GB host RAM) producing `qwen4_engram.q4e`, `qwen4_embed.q4e`, `qwen4_experts.q4e` (HOBBIT bit-sliced `Q4_0`), and `qwen4_backbone.q4e`.
- **Phase 2**: Core C++20 Qwen4-35B-A3B engine (`engine/core`, `engine/cpu_oryon`, `engine/io_ufs`) with logits verified against reference numerics (`tools/q4e_quantizer/verify_engine_reference.py`).
- **Phase 3**: Hexagon HTP v79 backend (`engine/npu_htp_v79`) built with `ghcr.io/snapdragon-toolchain/arm64-android` via FastRPC Unsigned PD and 128B HVX kernels.
- **Phase 4–9**: Two-tier expert cache + bypass DMA, Layer $L+1$ lookahead prefetch, optional N-gram / native MTP speculative decoding (`docs/PHASE9_MTP.md`), OpenAI-compatible HTTP server, and embedded JNI Android chat APK (`app/`).

---

## 5. Repository Layout

```text
├── app/                        # Gradle-free Android WebView chat APK (Java + HTML/JS)
├── assets/                     # Project icon
├── docs/
│   ├── ARCHITECTURE.md
│   ├── PHASE9_MTP.md
│   └── Q4E_FORMAT.md
├── engine/
│   ├── common/                 # Shared .q4e binary format headers
│   ├── core/                   # Static 40-layer Qwen4 loop, scheduler, tokenizer, HTTP, JNI
│   ├── cpu_oryon/              # ARMv8.7-A i8mm/asimddp kernels (GDN, GR, Fiddler fallback)
│   ├── io_ufs/                 # O_DIRECT pread64 pool, Engram LRU, S3-FIFO + HOBBIT cache
│   └── npu_htp_v79/            # Hexagon HTP v79 FastRPC + HVX 128B DSP backend
├── scripts/
│   ├── bench_mtp_device.sh
│   ├── build_apk.ps1
│   ├── build_engine.ps1
│   ├── build_gpu_bench.ps1
│   ├── build_hexagon_docker.ps1
│   ├── build_npu_htp.ps1
│   ├── build_probe.ps1
│   ├── deploy_android.ps1
│   └── run_probe_adb.ps1
└── tools/
    ├── bench_adreno_gpu.cpp    # Adreno 830 OpenCL/Vulkan vs Oryon CPU micro-benchmark
    ├── make_mtp_head.py        # Native MTP head converter (qwen4_mtp.q4e)
    ├── make_q6_backbone.py     # Q6_0 backbone repacker
    ├── probe_sd8elite/         # Standalone Android ARM64 hardware probe
    ├── q4e_quantizer/          # Streaming Qwen4 -> .q4e quantizer, validator & push tool
    └── validate_mtp_head.py
```
