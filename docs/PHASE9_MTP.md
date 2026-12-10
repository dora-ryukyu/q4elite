# Phase 9: Native MTP Self-Speculative Decoding

Status: implementation and on-device evaluation complete (`--speculative-mtp` remains opt-in, default off).

## 1. What the checkpoint ships

`models/Qwen4-35B-A3B-FP8` contains the trained MTP head (1,565 tensors):

| Part | Tensors | Params | Stored as |
|---|---:|---:|---|
| `mtp.fc_embedding` / `mtp.fc_hidden` | 2 | 8,388,608 | BF16 (merged into `eh_proj`) |
| `mtp.pre_fc_norm_*`, block attn/MLP/hc, head mixer, router | 27 | 44,929,792 | BF16 |
| `mtp.layers.0.mlp.experts.{0..255}` | 1,536 | 805,306,368 | FP8 E4M3 + 128x128 `weight_scale_inv` |

The block is architecturally one full-attention QSA layer (same shapes as trunk layer 39)
preceded by `eh_proj` and followed by its own hyper-connection head mixer. The output
projection is the shared `lm_head` (Q8_0, 248,320 x 2048). Reference semantics:
upstream llama.cpp's `qwen4exp.cpp` (`graph_mtp()`, lines 590-683) and
`conversion_qwen4exp.py` (`_MTP_EXTRA` / `eh_proj` merge).

Semantics that are easy to get wrong, confirmed in the reference:

* `h_norm` is **one RMSNorm over the full `hc * hidden = 8192`** residual, not per stream
  (`// one RMS over the whole hc*n_embd trunk residual, not per hc stream`).
* `e_norm` is a 2048-wide RMSNorm of the token embedding, repeated to 4 streams.
* `eh_in = concat([e_norm ; h_norm_s])` per stream; `eh_proj` is `[2048, 4096]` HF layout.
* `pre_fc_norm_*` gammas must be applied with the `1 + w` shift. The upstream converter's
  `name.endswith("norm.weight")` rule does not match `norm_embedding.weight` /
  `norm_hidden.weight`, but the trained weights and an A/B run prove they are zero-centred:
  raw gammas leave the first draft at rank ~190k of 248k, `1 + w` predicts the trunk's
  argmax (rank 0) in most rounds. `hc_norm`, `q_norm`, `k_norm` and the indexer layernorms
  keep the same shift used by the trunk.
* Draft step at trunk position `p` consumes `(h_{p-1}, token_p)`, attends at position `p`,
  emits `h_p` and logits for `p+1`. The chain is self-feeding after the first step.

## 2. Conversion (`tools/make_mtp_head.py`)

Writes **one additive file**, `models/qwen4_35b_a3b_q4e/qwen4_mtp.q4e` (backbone container,
`file_kind = 1`), with the HF `mtp.*` names so the runtime indexes it like the trunk mmap.
Existing `.q4e` files and `tools/q4e_quantizer/` are untouched.

```powershell
uv run --with numpy python tools/make_mtp_head.py
uv run --with numpy python tools/validate_mtp_head.py   # read-only structural check
```

* Dense weights: `Q8_0` (58.5 MB total), norms/router/inject: `F32`.
* MTP experts: plain `Q4_0` (453.0 MB; `--expert-quant q8_0` gives 805 MB).
* `fc_embedding` + `fc_hidden` merged into `mtp.eh_proj.weight [2048, 4096]`.
* Every tensor is decoded back from the written bytes and checked against the source:
  worst sampled `cos = 0.9919` (Q4_0 expert), Q8_0 >= 0.9999.
* Output: 511.68 MB, 796 tensors,
  `sha256=9737d045400ce4f46fba92e9663943dfb26f8c4ea8e7e345bb0d5291db335372`
  (see `qwen4_mtp.manifest.json`).

## 3. Runtime design

New CLI flags:

```sh
--mtp-file qwen4_mtp.q4e      # explicit file (default when --speculative-mtp > 0)
--speculative-mtp 3           # K drafts per verify, temp=0 only
```

`Qwen4Model` owns a second `QsaLayerState` (`mtp_qsa_`) plus the block weights; the QSA
token path was refactored into `qsa_token_impl(lw, state, ...)` so the MTP block reuses the
exact trunk kernels. The draft MoE uses the Q4_0 matvec directly on the mmap'ed MTP experts
(no `ExpertCache` involvement, no NPU).

State machine:

1. **Prefill sync** — after every non-verify `forward_tokens`, the pre-mixer `res_hc` rows
   are fed through the MTP block at the same positions, populating the MTP KV for the whole
   context (logits and the head mixer are skipped: the head is only needed for drafts).
   Position 0 has no `h_{-1}`; it is seeded with its own `h_0` so the dense cache stays
   aligned with absolute positions.
2. **Draft** — `mtp_draft(next_token, K)` runs K self-feeding steps at
   `cur_pos_ .. cur_pos_+K-1`, each producing logits (argmax) and `h_p`.
3. **Verify** — the Q8 trunk runs the existing `forward_tokens_verify()` on
   `[next_token, d1..dK]` and accepts the greedy prefix.
4. **Rollback** — `rollback_verify(keep)` truncates the trunk state and the MTP KV to
   `snap_pos_ + min(keep, K)`. When every draft is accepted (`keep = K+1`) the draft chain
   stopped one row early, so the missing KV row for the final committed token is appended
   from the last draft hidden.

`--speculative-ngram` keeps working; MTP takes priority when both are enabled.

## 4. Cost model

Per draft: one 2048x4096 `eh_proj` x4 streams (33.5 M MAC), one QSA layer (28.5 M), MoE
8 experts (28 M) **plus the shared `lm_head` matvec (508 M MAC, ~12-20 ms on the phone)**.
So one draft costs roughly 1/6 of a decode token; the verify pass is the existing
`T(M)/T(1)` cost. Break-even needs roughly:

```
tokens_per_verify > T(K+1)/T(1) + K/6
K=3:  > 2.48 + 0.5 = ~3.0
K=2:  > 2.19 + 0.33 = ~2.5
K=1:  > 1.74 + 0.17 = ~1.9  (i.e. K=1 cannot pay for itself)
```

So K=3 is only profitable with very high acceptance; K=2 needs ~83% per-draft acceptance.
This is the Step-0 gate the plan asks for.

## 5. Validation

* `-Wall -Wextra -Werror` Android arm64 build: pass, `build/android-arm64/q4elite`
  (7,266,224 bytes).
* PC x86 reference port (WSL, scalar kernels) runs the same source and the same `.q4e`
  files; used for the acceptance gate without the phone.
* `Q4E_TEST_ROLLBACK=1` with MTP loaded+active: `cos` 0.9980-0.9991, all argmax equal,
  no desync.
* Pending: on-device `--test-npu`, and interleaved `prompt_ja` / `prompt_summary_ja` /
  `prompt_code` throughput with thermal logging.

## 6. Results

### 6.1 PC reference port (acceptance only, 2026-12-09)

Greedy, `hobbit-thresh 0`, Q4_0 MTP experts, Q8 target:

| Prompt | ctx | K | accepted | draft accept | tokens/verify |
|---|---:|---:|---:|---:|---:|
| `prompt_ja` | 22 | 3 | 9/16 | 56.2% | 2.12 |
| `prompt_ja` | 22 | 2 | 9/14 | 64.3% | 2.12 |
| `prompt_ja` | 22 | 1 | 6/10 | 60.0% | 1.60 |
| `prompt_summary_ja` | 149 | 3 | 11/16 | 68.8% | 2.57 |
| `prompt_code` | 351 | 3 | 11/16 | 73.3% | 2.83 |

### 6.2 Xiaomi 15 Ultra (Snapdragon 8 Elite, Android 17, HTP v79)

Binary `7,270,496 B`, MTP file SHA-256 verified on device. Flags: `--backend hybrid
--threads 6 --io-threads 4 --expert-cache-mb 2048 --dsp-va-mb 1536 --hobbit-thresh 0.08
--temp 0 --speculative-mtp 3`; interleaved A/B with `cpu*_max` / `bat_t` logged.

Acceptance (first run, 30.0-32.2°C):

| Prompt | ctx | accepted | draft accept | tokens/verify |
|---|---:|---:|---:|---:|
| `prompt_ja` | 22 | 19/31 | 61.3% | 2.36 |
| `prompt_summary_ja` | 535 | 67/79 | 84.8% | 3.23 |
| `prompt_code` | 355 | 45/52 | 86.5% | 3.25 |
| `prompt_2k_ja` | 2452 | 20/27 | 74.1% | 2.67 |

Real verify cost (`Q4E_BENCH_VERIFY_MTP`, `forward_tokens_verify` including every row's
head mixer + lm_head, 100.6 ms/token decode reference):

| M | ms | T(M) |
|---:|---:|---:|
| 2 | 157.2 | 1.56 |
| 3 | 260.7 | 2.64 |
| 4 | 266.4 | 2.66 |
| 5 | 338.7 | 3.25 |

Where the M=4 verify time goes (311 ms at 1.69 GHz throttled; the ratio holds):

| stage | ms | share |
|---|---:|---:|
| routed experts | 129.5 | 42% |
| gdn_proj | 50.2 | 16% |
| hc | 28.5 | 9% |
| lm_head (4 rows) | 25.7 | 8% |
| gdn_state | 17.9 | 6% |
| qsa_proj | 13.9 | 4% |
| shared/router/qsa_attn | 11.1 | 4% |

The routed part is dominated by expert-cache promotion / UFS traffic, not MACs (the
`--test-npu` hot-cache bench is 0.24 ms/expert), so a fused `gate+up` matmul would not
move `T(4)` much. The dense stages are page-cache-bandwidth bound and nearly independent
of M, which is exactly why `T(4) < 4`.

### 6.2b Drafter cost (`mtp.draft_lm_head`, Q4_0 copy of lm_head)

`tools/make_mtp_head.py --draft-lm-head q4_0` appends `mtp.draft_lm_head.weight`
(`248320 x 2048`, Q4_0, 287 MB) and the engine uses it only for draft logits (the target
still verifies with the Q8 head). Measured on device:

| build | draft ms / round (K=3) | accept (summary / ja / code) |
|---|---:|---|
| shared Q8 lm_head | 45.8 / 45.7 / 44.0 | 84.8% / 61.3% / 86.5% |
| Q4 draft head | 39.8 / 40.1 / 38.4 | 84.8% / 60.0% / 84.9% |

Only ~13% cheaper (the 2048-wide matvec is compute/latency bound, not byte bound), and
acceptance is unchanged within noise. Kept because it is free at runtime, but it is not
the lever.

Honest throughput after folding draft + rollback into the decode accounting (the first
build printed decode tok/s without them; the current build adds them in
`add_speculative_ms`), interleaved at 39-40°C:

| Run | prefill tok/s | decode tok/s | delta |
|---|---:|---:|---:|
| `summary` base | 22.10 | 7.82 | — |
| `summary` MTP | 19.82 | **8.50** | **+8.7%** (MTP run was more throttled) |
| `ja` base | 12.74 | 9.08 | — |
| `ja` MTP | 12.68 | 6.76 | **-25.6%** |
| `code` base | 20.44 | 7.69 | — |
| `code` MTP | 19.69 | 7.54 | **-1.9%** |

Round economics at K=3: `T(4)=2.66` token-equivalents + 3 drafts (45 ms ≈ 0.42) +
rollback (0.08) ≈ 3.16 for `tokens/verify` accepted. Break-even is therefore ~3.2
tokens/verify: the 535-token summary (3.23) is a small win, the short casual prompt
(2.36) loses, code (3.25) is neutral within thermal noise. The prefill sync costs a
further ~11% one-time.

* `Q4E_TEST_ROLLBACK=1`: CPU cos 0.9992-0.9997, hybrid 0.9988-0.9997, all argmax equal,
  no `WARN|ERROR|NaN|FAIL`; `--test-npu` 26/26 PASS.
* Greedy text is not bit-identical to sequential decoding (batch-vs-sequential numerics,
  the same property as the Phase 6 N-gram drafter); every emitted token is the verifier's
  argmax for that batch.

### 6.3 Verdict

**Correct and exact, but only break-even on this engine: keep default off.** The trained
head accepts 85% of drafts on structured text and the state machine is lossless, yet the
charged draft `lm_head` (~14 ms each) and `T(4)=2.66` mean only prompts with
`tokens/verify > ~3.2` pay off. Short casual chat is a clear loss (2.36), so the flag must
stay explicit.

Next levers, in order of expected value:

1. **Batched prefill sync** — the -11% prefill is a one-time per-request cost; batching the
   MTP pass (matmul instead of per-token matvec) should cut it to ~-3%.
2. **Adaptive K / auto-disable** — the short-chat regression is unavoidable at K=3 with
   `tokens/verify < 3.2`; an online acceptance controller (or simply K=1 for chat) fixes it.
3. **Reduce the target's fixed per-batch cost** — the dense stages (92 ms of the M=4
   verify) are page-cache-bandwidth bound. Track 3's HTP dense offload is the only lever
   that also speeds up plain decode; Track 2's `gate+up` fusion will not move `T(4)`.
4. **AWQ 4-bit backbone** — a faster dense stage would lift both baseline and MTP.
