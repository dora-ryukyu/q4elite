# `.q4e` Binary Format v1 Specification (`q4elite`)

Custom 4-file `O_DIRECT`-aligned format tailored for **Qwen/Qwen4-35B-A3B** (text-only) on **Snapdragon 8 Elite (Hexagon HTP v79 + Oryon Gen 2 + UFS 4.1)** (reference device: Xiaomi 15 Ultra).

All multi-byte integers and floating-point fields are **little-endian**. Every payload and slice intended for `O_DIRECT` UFS 4.1 reads is aligned to **4096 bytes**.

---

## 1. File Set Overview (Text-Only Profile)

Vision (`model.visual.*`) and MTP (`mtp.*`) tensors are omitted during conversion.

| File | Contents | Residency on 16 GB Android Device | Approx. Size (`Qwen4-35B-A3B`) |
|---|---|---|---:|
| `qwen4_backbone.q4e` | All dense projections (GDN 30L, QSA 10L + indexer, Layer 1 PLE projections/conv/norms), 4-stream Hyper-Connections, routers (`mlp.gate`), shared experts, `lm_head` | Pinned in RAM / `rpcmem` DMA-BUF | **~1.83 GB** (`Q4_0` dense) / **~2.55 GB** (`Q8_0` dense) |
| `qwen4_experts.q4e` | All 40 × 256 = 10,240 routed MoE experts in Bit-Sliced HOBBIT `Q4_0` | Hot ~45–50% in RAM/NPU S3-FIFO cache (~7.5–8.0 GB); full file on UFS 4.1 | **~18.12 GB** (`16.88 GiB`, `1,769,472 B` / expert) |
| `qwen4_engram.q4e` | Layer 1 PLE N-gram table (`128` shards concatenated) + exact `int64` hash metadata | UFS 4.1 `O_DIRECT` + 128 MB Zipf RAM LRU cache | **~21.76 GB** (`20.27 GiB`, `Q8_ROW128`) or **~41.0 GB** (`BF16`) |
| `qwen4_embed.q4e` | `model.language_model.embed_tokens.weight` (`248,320 × 2048`) | UFS 4.1 `O_DIRECT` + 16 MB hot-token RAM cache | **~0.51 GB** (`0.48 GiB`, `Q8_ROW`) |

---

## 2. Common Header (`Q4ECommonHeader`, 64 bytes at offset 0)

Every `.q4e` file begins with a 64-byte `Q4ECommonHeader` (matching `engine/common/q4e_format.h`):

| Offset | Size | Field | Description |
|---:|---:|---|---|
| 0 | 8 | `magic[8]` | `"Q4ELITE1"` |
| 8 | 4 | `version` | `1` |
| 12 | 4 | `file_kind` | `1=BACKBONE`, `2=EXPERTS`, `3=ENGRAM`, `4=EMBED` |
| 16 | 8 | `header_bytes` | Total header/index size rounded up to `4096` (payload starts at `header_bytes`) |
| 24 | 8 | `payload_bytes` | Byte length of payload section |
| 32 | 4 | `hidden_size` | `2048` |
| 36 | 4 | `num_hidden_layers` | `40` |
| 40 | 4 | `num_experts` | `256` |
| 44 | 4 | `moe_intermediate_size` | `512` |
| 48 | 4 | `vocab_size` | `248320` |
| 52 | 4 | `flags` | Bit 0: `v_order_hf_grouped` (`1` = raw HF grouped V-head layout); Bit 1: `norms_raw_hf` (`1` = raw HF zero-centered gammas preserved) |
| 56 | 8 | `reserved` | `0` |

---

## 3. Data Types (`Q4EDType`)

| ID | Name | Layout |
|---:|---|---|
| `0` | `F32` | IEEE 754 float32 |
| `1` | `F16` | IEEE 754 float16 |
| `2` | `BF16` | bfloat16 (`uint16` upper 16 bits of float32) |
| `3` | `Q8_0` | Blocks of **32** elements: `fp16 scale (2 B)` + `int8[32] (32 B)` = **34 B / block**. Value: `d * q` (`q in [-127, 127]`) |
| `4` | `Q4_0` | Blocks of **32** elements: `fp16 scale (2 B)` + `uint8[16] nibbles (16 B)` = **18 B / block**. Linear-pair packing: `byte[j]` low nibble (`& 0x0F`) = element `2*j`, high nibble (`>> 4`) = element `2*j + 1`; value = `d * (q - 8)` (`q in [0, 15]`) |
| `5` | `Q4_0_BITSLICED` | Bit-sliced 2+2 bit layout across two contiguous 4KB-aligned slices (Section 5) |
| `6` | `Q8_ROW128` | Row-wise `Q8` for `width = 128`: `float32 scale (4 B)` + `int8[128] (128 B)` + `4 B zero pad` = **136 B / row** (8-byte aligned) |
| `7` | `Q8_ROW` | Row-wise `Q8` for arbitrary width `W`: `float32 scale (4 B)` + `int8[W]` + pad to 8-byte multiple |

---

## 4. `qwen4_backbone.q4e` (`file_kind = 1`)

- Bytes `0..63`: `Q4ECommonHeader`
- Bytes `64..127`: `Q4EBackboneHeader` (`uint32 num_tensors`, `uint32 config_json_bytes`, `uint64 config_json_offset`, `uint64 table_offset`, `reserved[40]`)
- `config_json_offset`: Raw `config.json` UTF-8 metadata (padded to 64 B)
- `table_offset`: Array of `num_tensors` `Q4ETensorEntry` structs (`160 B` each: `char name[96]`, `uint32 dtype`, `uint32 ndim`, `uint64 shape[4]`, `uint64 data_offset`, `uint64 data_bytes`, `uint64 reserved`)
- `header_bytes`: Aligned to `4096`; tensor payloads aligned to `64` bytes (with `4096` padding before `lm_head.weight`).
- **HF semantics preserved**:
  - `A_log`, `dt_bias`, `conv1d`, `hc_norm`, `q_norm`, `k_norm`, `ple.norm_*`, `indexer.*_layernorm` are stored in `F32` (exact raw HF values; runtime applies `-exp(A_log)` and `(1 + gamma)` where zero-centered).
  - `embed_tokens` is excluded from `qwen4_backbone.q4e` and placed in `qwen4_embed.q4e`.

---

## 5. `qwen4_experts.q4e` (`file_kind = 2`) — Bit-Sliced HOBBIT `Q4_0`

- Bytes `0..63`: `Q4ECommonHeader`
- Bytes `64..127`: `Q4EExpertsHeader` (`uint32 expert_stride_bytes`, `uint32 slice0_bytes`, `uint32 slice1_bytes`, `uint32 blocks_per_expert`, `uint32 gate_blocks`, `uint32 up_blocks`, `uint32 down_blocks`, `uint32 pad[9]`)
- Payload begins at offset `4096`.
- Total experts = `num_hidden_layers * num_experts` (`40 * 256 = 10,240`), stored in `(layer, expert_id)` row-major order.
- Each expert occupies `expert_stride_bytes = slice0_bytes + slice1_bytes` (both `slice0_bytes` and `slice1_bytes` padded individually to **4096-byte multiples**).
- Inside each expert, matrices are flattened in exact order:
  1. `gate_proj` (`[d_ff, hidden_size]`, first half `[:d_ff, :]` of HF `gate_up_proj`)
  2. `up_proj` (`[d_ff, hidden_size]`, second half `[d_ff:, :]` of HF `gate_up_proj`)
  3. `down_proj` (`[hidden_size, d_ff]`)
- **Bit-exact 2+2 bit decomposition** over blocks of 32 weights:
  - Quantize block $B = \{w_0, \dots, w_{31}\}$ with symmetric range $[-8, +7]$:
    $$d = \frac{\max_i |w_i|}{7.0}, \quad q_i = \text{clamp}\left(\text{round}(w_i / d) + 8,\ 0,\ 15\right)$$
  - Split every 4-bit code $q_i \in [0, 15]$ into:
    - **High 2 bits**: $h_i = q_i \gg 2 \in \{0, 1, 2, 3\}$
    - **Low 2 bits**: $l_i = q_i \& 3 \in \{0, 1, 2, 3\}$
  - Pack 4 codes per byte (LSB-first):
    $$\text{byte}[k] = c_{4k} \mid (c_{4k+1} \ll 2) \mid (c_{4k+2} \ll 4) \mid (c_{4k+3} \ll 6)$$
  - **Slice 0 (Base 2-bit, contiguous 4KB-aligned)**:
    - `scales_fp16[num_blocks]` (`2 B * num_blocks`) followed by `q_hi[num_blocks * 8 B]`, zero-padded to 4096 B.
    - For `Qwen4-35B-A3B` (`98,304` blocks/expert): `196,608 + 786,432 = 983,040 B` (**240 × 4KB**, exact fit, 0 padding!).
    - Approximate 2-bit reconstruction: $\hat{w}_i^{(2b)} = d \cdot (4 h_i - 6.5)$.
  - **Slice 1 (Refinement 2-bit, immediately contiguous after Slice 0)**:
    - `q_lo[num_blocks * 8 B]`, zero-padded to 4096 B.
    - For `Qwen4-35B-A3B`: `786,432 B` (**192 × 4KB**, exact fit, 0 padding!).
  - **Full `Q4_0` reconstruction** (single contiguous `1,769,472 B` = **432 × 4KB** read):
    $$q_i = (h_i \ll 2) \mid l_i, \quad \hat{w}_i^{(4b)} = d \cdot (q_i - 8)$$

---

## 6. `qwen4_engram.q4e` (`file_kind = 3`)

- Bytes `0..63`: `Q4ECommonHeader`
- Bytes `64..511`: `Q4EEngramHeader`:
  - `uint32 ple_layer_idx` (`0`-based decoder index, `1` for `Qwen4-35B-A3B` since `ple_layer_ids=[2]` is 1-based)
  - `uint32 ngram_size` (`3`)
  - `uint32 heads_per_ngram` (`8`)
  - `uint32 num_heads` (`16`)
  - `uint32 row_dim` (`128`)
  - `uint32 row_dtype` (`6=Q8_ROW128` or `2=BF16`)
  - `uint32 row_stride_bytes` (`136` for `Q8_ROW128`, `256` for `BF16`)
  - `uint32 eos_token_id`, `uint32 image_token_id`
  - `uint64 total_rows`
  - `uint64 multipliers[8]` (`int64` / `uint64` hash multipliers read verbatim from checkpoint)
  - `uint64 head_offsets[32]`
  - `uint64 head_vocab_sizes[32]`
- Payload begins at offset `4096`, containing all `shard_0 .. shard_{split_ngram_parts-1}` concatenated in ascending shard index order.
- Each row index $r \in [0, \text{total\_rows})$ resides at byte offset `4096 + r * row_stride_bytes`.

---

## 7. `qwen4_embed.q4e` (`file_kind = 4`)

- Bytes `0..63`: `Q4ECommonHeader`
- Bytes `64..127`: `Q4EEmbedHeader` (`uint32 vocab_size`, `uint32 hidden_size`, `uint32 row_dtype`, `uint32 row_stride_bytes`, `reserved[48]`)
- Payload begins at offset `4096`. Each token row $t \in [0, \text{vocab\_size})$ resides at `4096 + t * row_stride_bytes` (`Q8_ROW`: `4 B float32 scale + 2048 B int8 = 2052 B`, padded to `2056 B`).
