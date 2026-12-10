#!/usr/bin/env python3
"""Offline synthetic verification suite for Qwen4-35B-A3B -> .q4e conversion (BF16 & FP8)."""

from __future__ import annotations

import json
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np

from convert_qwen4 import convert_checkpoint
from q4e_schema import (
    COMMON_HEADER_FMT,
    DISK_ALIGN,
    EMBED_HEADER_FMT,
    ENGRAM_HEADER_FMT,
    EXPERTS_HEADER_FMT,
    MAGIC,
    DType,
    FileKind,
    unpack_common_header,
)
from quant_ops import (
    dequantize_q4_0,
    dequantize_q4_0_bitsliced,
    dequantize_q8_0,
    dequantize_q8_row,
    f32_to_bf16_bytes,
    quantize_q4_0,
    quantize_q4_0_bitsliced,
    quantize_q8_0,
    quantize_q8_row,
)
from safetensors_stream import FP8_E4M3_LUT


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _encode_fp8_e4m3_blockwise(mat: np.ndarray, block: int = 128) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = mat.shape
    sr = (rows + block - 1) // block
    sc = (cols + block - 1) // block
    scales = np.zeros((sr, sc), dtype=np.float32)
    q_u8 = np.zeros((rows, cols), dtype=np.uint8)
    for r0 in range(0, rows, block):
        for c0 in range(0, cols, block):
            r1 = min(r0 + block, rows)
            c1 = min(c0 + block, cols)
            sub = mat[r0:r1, c0:c1]
            amax = float(np.max(np.abs(sub)))
            s = max(amax / 448.0, 1e-6)
            scales[r0 // block, c0 // block] = s
            target = (sub / s).reshape(-1, 1)
            # Nearest OCP E4M3 entry (skip NaN index 127 & 255)
            valid = FP8_E4M3_LUT.copy()
            valid[127] = 1e9
            valid[255] = 1e9
            idx = np.argmin(np.abs(target - valid[None, :]), axis=1).astype(np.uint8)
            q_u8[r0:r1, c0:c1] = idx.reshape(r1 - r0, c1 - c0)
    return q_u8, scales


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> dict[str, str]:
    header = {}
    offset = 0
    payloads = []
    for name, (dt, shape, raw) in tensors.items():
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        payloads.append(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for p in payloads:
            f.write(p)
    return {name: path.name for name in tensors}


def _build_synthetic_checkpoint(model_dir: Path, fp8: bool, rng: np.random.Generator) -> dict[str, np.ndarray]:
    model_dir.mkdir(parents=True, exist_ok=True)
    H, D_FF, N_EXP, N_LAYERS, VOCAB = 256, 128, 4, 4, 512
    PLE_ROWS_PER_SHARD, N_SHARDS, PLE_DIM = 64, 4, 128

    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "image_token_id": 501,
        "text_config": {
            "hidden_size": H,
            "num_hidden_layers": N_LAYERS,
            "num_experts": N_EXP,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": D_FF,
            "shared_expert_intermediate_size": D_FF,
            "vocab_size": VOCAB,
            "eos_token_id": 500,
            "hc_count": 4,
            "hc_lowrank": 64,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "ple_layer_ids": [2],
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "split_ngram_parts": N_SHARDS,
            "ple_conv_kernel_size": 4,
        },
    }
    if fp8:
        cfg["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    ref: dict[str, np.ndarray] = {}
    shard0: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    shard1: dict[str, tuple[str, tuple[int, ...], bytes]] = {}

    def add_float(target: dict, name: str, arr: np.ndarray, allow_fp8: bool = True) -> None:
        arr32 = arr.astype(np.float32)
        ref[name] = arr32
        if fp8 and allow_fp8 and arr32.ndim == 2 and min(arr32.shape) >= 128:
            q_u8, sc = _encode_fp8_e4m3_blockwise(arr32)
            target[name] = ("F8_E4M3", arr32.shape, q_u8.tobytes())
            sname = name.removesuffix(".weight") + ".weight_scale_inv"
            target[sname] = ("F32", sc.shape, sc.tobytes())
        else:
            target[name] = ("BF16", arr32.shape, f32_to_bf16_bytes(arr32))

    # Vision + MTP tensors (must be cleanly skipped!)
    shard0["model.visual.blocks.0.attn.proj.weight"] = ("BF16", (16, 16), f32_to_bf16_bytes(np.ones((16, 16))))
    shard0["mtp.fc_hidden.weight"] = ("BF16", (16, 16), f32_to_bf16_bytes(np.ones((16, 16))))

    # Embed & LM Head
    add_float(shard0, "model.language_model.embed_tokens.weight", rng.normal(0, 0.2, (VOCAB, H)), allow_fp8=False)
    add_float(shard0, "lm_head.weight", rng.normal(0, 0.2, (VOCAB, H)), allow_fp8=False)

    # Layers
    for l in range(N_LAYERS):
        t = shard0 if l < 2 else shard1
        add_float(t, f"model.language_model.layers.{l}.attn_hyper_connection.hc_norm.weight", rng.normal(0, 0.1, (H,)), False)
        add_float(t, f"model.language_model.layers.{l}.mlp.gate.weight", rng.normal(0, 0.1, (N_EXP, H)), False)
        add_float(t, f"model.language_model.layers.{l}.mlp.shared_expert.gate_proj.weight", rng.normal(0, 0.2, (D_FF, H)))
        if l < 3:
            add_float(t, f"model.language_model.layers.{l}.linear_attn.A_log", rng.normal(-2, 0.5, (16,)), False)
            add_float(t, f"model.language_model.layers.{l}.linear_attn.in_proj_qkv.weight", rng.normal(0, 0.2, (H, H)))
        else:
            add_float(t, f"model.language_model.layers.{l}.self_attn.q_proj.weight", rng.normal(0, 0.2, (H, H)))
            add_float(t, f"model.language_model.layers.{l}.self_attn.indexer.index_qk_proj.weight", rng.normal(0, 0.2, (H, H)))

        if not fp8:
            gu = rng.normal(0, 0.2, (N_EXP, 2 * D_FF, H)).astype(np.float32)
            dn = rng.normal(0, 0.2, (N_EXP, H, D_FF)).astype(np.float32)
            ref[f"layer.{l}.experts.gate_up_proj"] = gu
            ref[f"layer.{l}.experts.down_proj"] = dn
            t[f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"] = ("BF16", gu.shape, f32_to_bf16_bytes(gu))
            t[f"model.language_model.layers.{l}.mlp.experts.down_proj"] = ("BF16", dn.shape, f32_to_bf16_bytes(dn))
        else:
            for e in range(N_EXP):
                g = rng.normal(0, 0.2, (D_FF, H)).astype(np.float32)
                u = rng.normal(0, 0.2, (D_FF, H)).astype(np.float32)
                d = rng.normal(0, 0.2, (H, D_FF)).astype(np.float32)
                ref[f"layer.{l}.e.{e}.gate"] = g
                ref[f"layer.{l}.e.{e}.up"] = u
                ref[f"layer.{l}.e.{e}.down"] = d
                add_float(t, f"model.language_model.layers.{l}.mlp.experts.{e}.gate_proj.weight", g)
                add_float(t, f"model.language_model.layers.{l}.mlp.experts.{e}.up_proj.weight", u)
                add_float(t, f"model.language_model.layers.{l}.mlp.experts.{e}.down_proj.weight", d)

    # Layer 1 PLE (note config ple_layer_ids=[2] -> 0-based index 1)
    add_float(shard0, "model.language_model.layers.1.ple.key_proj.weight", rng.normal(0, 0.2, (H, H)))
    mults = np.array([1000000007, 1000000009, 1000000021], dtype=np.int64)
    offs = np.arange(16, dtype=np.int64) * 16
    vocs = np.full(16, 16, dtype=np.int64)
    shard0["model.language_model.layers.1.ple.ple_embedding.layer_multipliers"] = ("I64", mults.shape, mults.tobytes())
    shard0["model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"] = ("I64", offs.shape, offs.tobytes())
    shard0["model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"] = ("I64", vocs.shape, vocs.tobytes())
    ref["ple.mults"] = mults

    ple_scale = 0.0125
    if fp8:
        sc_arr = np.array([ple_scale], dtype=np.float32)
        shard0["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"] = ("F32", (1,), sc_arr.tobytes())

    ple_all = []
    for s in range(N_SHARDS):
        arr = rng.normal(0, 0.5, (PLE_ROWS_PER_SHARD, PLE_DIM)).astype(np.float32)
        if fp8:
            q_u8, _ = _encode_fp8_e4m3_blockwise(arr / ple_scale, block=1024)
            # Use fixed scalar scale exactly like Qwen4-FP8 checkpoints
            idx_fp8 = np.argmin(np.abs((arr / ple_scale).reshape(-1, 1) - FP8_E4M3_LUT[None, :]), axis=1).astype(np.uint8)
            shard1[f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"] = (
                "F8_E4M3",
                (PLE_ROWS_PER_SHARD, PLE_DIM),
                idx_fp8.tobytes(),
            )
            ple_all.append(FP8_E4M3_LUT[idx_fp8].reshape(PLE_ROWS_PER_SHARD, PLE_DIM) * np.float32(ple_scale))
        else:
            shard1[f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"] = (
                "BF16",
                (PLE_ROWS_PER_SHARD, PLE_DIM),
                f32_to_bf16_bytes(arr),
            )
            ple_all.append(arr)
    ref["ple.table"] = np.concatenate(ple_all, axis=0)

    wmap = {}
    wmap.update(_write_safetensors(model_dir / "model-00001-of-00002.safetensors", shard0))
    wmap.update(_write_safetensors(model_dir / "model-00002-of-00002.safetensors", shard1))
    (model_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}, indent=2), encoding="utf-8")
    return ref


def test_quant_kernels() -> None:
    rng = np.random.default_rng(42)
    mat = rng.normal(0, 0.3, (128, 256)).astype(np.float32)

    q4 = quantize_q4_0(mat)
    dq4 = dequantize_q4_0(q4, mat.size).reshape(mat.shape)

    s, hi, lo, n_blk = quantize_q4_0_bitsliced(mat)
    assert n_blk == mat.size // 32
    dq4_bs = dequantize_q4_0_bitsliced(s, hi, lo, mat.size).reshape(mat.shape)
    dq2_bs = dequantize_q4_0_bitsliced(s, hi, None, mat.size).reshape(mat.shape)

    max_diff = float(np.max(np.abs(dq4 - dq4_bs)))
    assert max_diff == 0.0, f"Bit-sliced Q4_0 mismatch: {max_diff}"
    cos_q4 = _cos_sim(mat, dq4_bs)
    cos_q2 = _cos_sim(mat, dq2_bs)
    assert cos_q4 > 0.995, f"Q4 cosine too low: {cos_q4}"
    assert cos_q2 > 0.92, f"HOBBIT 2-bit cosine too low: {cos_q2}"

    q8 = quantize_q8_0(mat)
    dq8 = dequantize_q8_0(q8, mat.size).reshape(mat.shape)
    assert _cos_sim(mat, dq8) > 0.9999

    r8, st = quantize_q8_row(mat[:, :128])
    assert st == 136
    dqr8 = dequantize_q8_row(r8, 128, 128)
    assert _cos_sim(mat[:, :128], dqr8) > 0.9998
    print(f"[PASS] Quant kernels: bit-exact diff={max_diff}, cos(Q4)={cos_q4:.5f}, cos(2b)={cos_q2:.5f}")


def _verify_converted_output(out_dir: Path, ref: dict[str, np.ndarray], fp8: bool) -> None:
    # 1. Backbone checks
    bb = (out_dir / "qwen4_backbone.q4e").read_bytes()
    ch_bb = unpack_common_header(bb)
    assert ch_bb["magic"] == MAGIC and ch_bb["file_kind"] == FileKind.BACKBONE
    assert (ch_bb["header_bytes"] % DISK_ALIGN) == 0
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    tmap = manifest["files"]["backbone"]["tensors"]
    assert "lm_head.weight" in tmap
    assert not any(k.startswith(("model.visual.", "mtp.")) for k in tmap)
    assert "model.language_model.embed_tokens.weight" not in tmap

    # 2. Experts checks (alignment, bit-sliced roundtrip vs ref!)
    ex = (out_dir / "qwen4_experts.q4e").read_bytes()
    ch_ex = unpack_common_header(ex)
    assert ch_ex["file_kind"] == FileKind.EXPERTS
    eh = EXPERTS_HEADER_FMT.unpack(ex[64:128])
    stride, s0_b, s1_b, n_blk, g_blk, u_blk, d_blk = eh[:7]
    assert (s0_b % DISK_ALIGN) == 0 and (s1_b % DISK_ALIGN) == 0 and stride == s0_b + s1_b
    assert ch_ex["header_bytes"] == DISK_ALIGN

    # Verify Layer 2, Expert 3 weights match source
    layer, eid = 2, 3
    off = ch_ex["header_bytes"] + (layer * ch_ex["num_experts"] + eid) * stride
    slice0 = ex[off : off + s0_b]
    slice1 = ex[off + s0_b : off + stride]

    sc_bytes_tot = n_blk * 2
    hi_bytes_tot = n_blk * 8
    g_sc = slice0[: g_blk * 2]
    g_hi = slice0[sc_bytes_tot : sc_bytes_tot + g_blk * 8]
    g_lo = slice1[: g_blk * 8]
    if not fp8:
        ref_gate = ref[f"layer.{layer}.experts.gate_up_proj"][eid, :128, :]
    else:
        ref_gate = ref[f"layer.{layer}.e.{eid}.gate"]
    dq_gate = dequantize_q4_0_bitsliced(g_sc, g_hi, g_lo, ref_gate.size).reshape(ref_gate.shape)
    cos_g = _cos_sim(ref_gate, dq_gate)
    assert cos_g > (0.992 if fp8 else 0.995), f"Expert gate cos low ({fp8=}): {cos_g}"

    # 3. Engram checks
    eg = (out_dir / "qwen4_engram.q4e").read_bytes()
    ch_eg = unpack_common_header(eg)
    assert ch_eg["file_kind"] == FileKind.ENGRAM
    egh = ENGRAM_HEADER_FMT.unpack(eg[64 : 64 + ENGRAM_HEADER_FMT.size])
    ple_layer_idx, ngram_size, _, num_heads, row_dim, row_dtype, row_stride = egh[:7]
    total_rows = egh[10]
    mults = list(egh[11:14])
    assert ple_layer_idx == 1 and ngram_size == 3 and num_heads == 16 and row_dim == 128
    assert row_dtype == DType.Q8_ROW128 and row_stride == 136 and total_rows == 256
    assert mults == ref["ple.mults"].tolist()
    dq_ple = dequantize_q8_row(eg[ch_eg["header_bytes"] :], total_rows, row_dim)
    cos_ple = _cos_sim(ref["ple.table"], dq_ple)
    assert cos_ple > 0.9997, f"Engram cos low ({fp8=}): {cos_ple}"

    # 4. Embed checks
    em = (out_dir / "qwen4_embed.q4e").read_bytes()
    ch_em = unpack_common_header(em)
    assert ch_em["file_kind"] == FileKind.EMBED
    emh = EMBED_HEADER_FMT.unpack(em[64:128])
    vocab, hidden, em_dt, em_stride = emh[:4]
    assert vocab == 512 and hidden == 256 and em_dt == DType.Q8_ROW and em_stride == 264
    dq_em = dequantize_q8_row(em[ch_em["header_bytes"] :], vocab, hidden)
    cos_em = _cos_sim(ref["model.language_model.embed_tokens.weight"], dq_em)
    assert cos_em > 0.9998, f"Embed cos low: {cos_em}"

    tag = "FP8" if fp8 else "BF16"
    print(f"[PASS] Synthetic {tag} checkpoint -> .q4e verified: "
          f"cos(expert_gate)={cos_g:.5f}, cos(engram)={cos_ple:.6f}, cos(embed)={cos_em:.6f}")


def main() -> None:
    test_quant_kernels()
    rng = np.random.default_rng(1234)
    tmp_root = Path(tempfile.mkdtemp(prefix="q4e_test_"))
    try:
        for fp8 in (False, True):
            sub = "fp8" if fp8 else "bf16"
            m_dir = tmp_root / f"model_{sub}"
            o_dir = tmp_root / f"out_{sub}"
            ref = _build_synthetic_checkpoint(m_dir, fp8=fp8, rng=rng)
            convert_checkpoint(m_dir, o_dir)
            _verify_converted_output(o_dir, ref, fp8=fp8)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    print("ALL PHASE 1 TESTS PASSED!")


if __name__ == "__main__":
    main()
