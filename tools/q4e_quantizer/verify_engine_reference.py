#!/usr/bin/env python3
"""End-to-end numerical reference verification of q4elite on Android ARM64 via ADB."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from convert_qwen4 import _should_keep_f32_in_backbone, convert_checkpoint
from quant_ops import (
    bf16_bytes_to_f32,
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


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def _silu(x: np.ndarray | float) -> np.ndarray | float:
    return x * _sigmoid(x)


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(x)))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def _rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6, zero_centered: bool = True) -> np.ndarray:
    inv_rms = 1.0 / math.sqrt(float(np.mean(x * x)) + eps)
    scale = (1.0 + w) if zero_centered else w
    return x * inv_rms * scale


def _l2_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x / math.sqrt(float(np.sum(x * x)) + eps)


def _partial_rope_neox(vec: np.ndarray, rot_dim: int, pos: int, theta: float) -> np.ndarray:
    out = vec.copy()
    half = rot_dim // 2
    for i in range(half):
        inv_freq = theta ** (-2.0 * i / rot_dim)
        ang = pos * inv_freq
        c, s = math.cos(ang), math.sin(ang)
        x0, x1 = out[i], out[i + half]
        out[i] = x0 * c - x1 * s
        out[i + half] = x1 * c + x0 * s
    return out


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> dict[str, str]:
    import struct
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


def build_exact_topology_model(model_dir: Path, rng: np.random.Generator) -> tuple[dict, dict[str, np.ndarray]]:
    model_dir.mkdir(parents=True, exist_ok=True)
    H = 256
    D_FF = 128
    N_EXP = 8
    TOP_K = 4
    N_LAYERS = 4
    VOCAB = 512
    HC = 4
    HC_LR = 64
    N_H, N_KV, H_DIM = 4, 2, 64
    L_NK, L_NV, L_HKD, L_HVD, L_CONV = 2, 4, 64, 64, 4
    IDX_NH, IDX_DIM, IDX_RATIO, IDX_BUDGET = 2, 32, 4, 8
    PLE_ROWS_PER_SHARD, N_SHARDS, PLE_DIM, PLE_K, NGRAM_SZ = 64, 4, 128, 4, 3

    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "image_token_id": 501,
        "text_config": {
            "hidden_size": H,
            "num_hidden_layers": N_LAYERS,
            "num_experts": N_EXP,
            "num_experts_per_tok": TOP_K,
            "moe_intermediate_size": D_FF,
            "shared_expert_intermediate_size": D_FF,
            "vocab_size": VOCAB,
            "eos_token_id": 500,
            "hc_count": HC,
            "hc_lowrank": HC_LR,
            "head_dim": H_DIM,
            "num_attention_heads": N_H,
            "num_key_value_heads": N_KV,
            "linear_num_key_heads": L_NK,
            "linear_num_value_heads": L_NV,
            "linear_key_head_dim": L_HKD,
            "linear_value_head_dim": L_HVD,
            "linear_conv_kernel_dim": L_CONV,
            "indexer_n_heads": IDX_NH,
            "indexer_head_dim": IDX_DIM,
            "indexer_budget": IDX_BUDGET,
            "indexer_compress_ratio": IDX_RATIO,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {"rope_theta": 10000.0},
            "rms_norm_eps": 1e-6,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "ple_layer_ids": [2],
            "ngram_size": NGRAM_SZ,
            "heads_per_ngram": 8,
            "split_ngram_parts": N_SHARDS,
            "ple_conv_kernel_size": PLE_K,
        },
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    w: dict[str, np.ndarray] = {}
    sf: dict[str, tuple[str, tuple[int, ...], bytes]] = {}

    def add_f32_or_bf16(name: str, arr: np.ndarray, as_f32: bool = False) -> None:
        a = arr.astype(np.float32)
        w[name] = a
        if as_f32:
            sf[name] = ("F32", a.shape, a.tobytes())
        else:
            sf[name] = ("BF16", a.shape, f32_to_bf16_bytes(a))

    def init_w(shape: tuple[int, ...], std: float = 0.08) -> np.ndarray:
        return rng.normal(0.0, std, shape).astype(np.float32)

    add_f32_or_bf16("model.language_model.embed_tokens.weight", init_w((VOCAB, H), 0.15))
    add_f32_or_bf16("lm_head.weight", init_w((VOCAB, H), 0.15))
    add_f32_or_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", init_w((HC, H), 0.05), True)
    add_f32_or_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", init_w((HC_LR, HC * H)))
    add_f32_or_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", init_w((HC * H, HC_LR)))

    q_dim = L_NK * L_HKD
    v_dim = L_NV * L_HVD
    conv_dim = 2 * q_dim + v_dim

    for l in range(N_LAYERS):
        lp = f"model.language_model.layers.{l}."
        add_f32_or_bf16(lp + "attn_hyper_connection.hc_norm.weight", init_w((HC, H), 0.05), True)
        add_f32_or_bf16(lp + "attn_hyper_connection.input_mix_weight_down.weight", init_w((HC_LR, HC * H)))
        add_f32_or_bf16(lp + "attn_hyper_connection.input_mix_weight_up.weight", init_w((HC * H, HC_LR)))
        add_f32_or_bf16(lp + "attn_hyper_connection.block_inject_weight.weight", init_w((HC, HC * H), 0.05))

        add_f32_or_bf16(lp + "mlp_hyper_connection.hc_norm.weight", init_w((HC, H), 0.05), True)
        add_f32_or_bf16(lp + "mlp_hyper_connection.input_mix_weight_down.weight", init_w((HC_LR, HC * H)))
        add_f32_or_bf16(lp + "mlp_hyper_connection.input_mix_weight_up.weight", init_w((HC * H, HC_LR)))
        add_f32_or_bf16(lp + "mlp_hyper_connection.block_inject_weight.weight", init_w((HC, HC * H), 0.05))

        if l < 3:
            add_f32_or_bf16(lp + "linear_attn.A_log", rng.uniform(-2.0, -0.5, (L_NV,)), True)
            add_f32_or_bf16(lp + "linear_attn.dt_bias", init_w((L_NV,), 0.1), True)
            add_f32_or_bf16(lp + "linear_attn.conv1d.weight", init_w((conv_dim, 1, L_CONV), 0.15), True)
            add_f32_or_bf16(lp + "linear_attn.in_proj_qkv.weight", init_w((conv_dim, H)))
            add_f32_or_bf16(lp + "linear_attn.in_proj_z.weight", init_w((v_dim, H)))
            add_f32_or_bf16(lp + "linear_attn.in_proj_a.weight", init_w((L_NV, H)))
            add_f32_or_bf16(lp + "linear_attn.in_proj_b.weight", init_w((L_NV, H)))
            add_f32_or_bf16(lp + "linear_attn.norm.weight", np.ones((L_HVD,), dtype=np.float32) + init_w((L_HVD,), 0.05), True)
            add_f32_or_bf16(lp + "linear_attn.out_proj.weight", init_w((H, v_dim)))
        else:
            add_f32_or_bf16(lp + "self_attn.q_proj.weight", init_w((N_H * 2 * H_DIM, H)))
            add_f32_or_bf16(lp + "self_attn.k_proj.weight", init_w((N_KV * H_DIM, H)))
            add_f32_or_bf16(lp + "self_attn.v_proj.weight", init_w((N_KV * H_DIM, H)))
            add_f32_or_bf16(lp + "self_attn.o_proj.weight", init_w((H, N_H * H_DIM)))
            add_f32_or_bf16(lp + "self_attn.q_norm.weight", init_w((H_DIM,), 0.05), True)
            add_f32_or_bf16(lp + "self_attn.k_norm.weight", init_w((H_DIM,), 0.05), True)
            add_f32_or_bf16(lp + "self_attn.indexer.index_qk_proj.weight", init_w((IDX_NH * IDX_DIM + IDX_DIM, H)))
            add_f32_or_bf16(lp + "self_attn.indexer.q_layernorm.weight", init_w((IDX_DIM,), 0.05), True)
            add_f32_or_bf16(lp + "self_attn.indexer.k_layernorm.weight", init_w((IDX_DIM,), 0.05), True)

        if l == 1:
            add_f32_or_bf16(lp + "ple.key_proj.weight", init_w((HC * H, 16 * PLE_DIM), 0.05))
            add_f32_or_bf16(lp + "ple.value_proj.weight", init_w((H, 16 * PLE_DIM), 0.05))
            add_f32_or_bf16(lp + "ple.norm_key.weight", init_w((HC, H), 0.05), True)
            add_f32_or_bf16(lp + "ple.norm_query.weight", init_w((HC, H), 0.05), True)
            add_f32_or_bf16(lp + "ple.norm_conv.weight", init_w((HC, H), 0.05), True)
            add_f32_or_bf16(lp + "ple.conv1d.weight", init_w((HC * H, 1, PLE_K), 0.1), True)

            mults = np.array([1000000007, 1000000009, 1000000021], dtype=np.int64)
            offs = np.arange(16, dtype=np.int64) * 16
            vocs = np.full(16, 16, dtype=np.int64)
            w[lp + "ple.ple_embedding.layer_multipliers"] = mults
            w[lp + "ple.ple_embedding.ngram_heads_offsets"] = offs
            w[lp + "ple.ple_embedding.ngram_heads_vocab_sizes"] = vocs
            sf[lp + "ple.ple_embedding.layer_multipliers"] = ("I64", mults.shape, mults.tobytes())
            sf[lp + "ple.ple_embedding.ngram_heads_offsets"] = ("I64", offs.shape, offs.tobytes())
            sf[lp + "ple.ple_embedding.ngram_heads_vocab_sizes"] = ("I64", vocs.shape, vocs.tobytes())

            ple_shards = []
            for s in range(N_SHARDS):
                sh = init_w((PLE_ROWS_PER_SHARD, PLE_DIM), 0.2)
                ple_shards.append(sh)
                sf[lp + f"ple.ple_embedding.ngram_embedding.shard_{s}.weight"] = (
                    "BF16", sh.shape, f32_to_bf16_bytes(sh)
                )
            w["ple.table"] = np.concatenate(ple_shards, axis=0)

        add_f32_or_bf16(lp + "mlp.gate.weight", init_w((N_EXP, H), 0.2), True)
        add_f32_or_bf16(lp + "mlp.shared_expert.gate_proj.weight", init_w((D_FF, H)))
        add_f32_or_bf16(lp + "mlp.shared_expert.up_proj.weight", init_w((D_FF, H)))
        add_f32_or_bf16(lp + "mlp.shared_expert.down_proj.weight", init_w((H, D_FF)))
        add_f32_or_bf16(lp + "mlp.shared_expert_gate.weight", init_w((1, H), 0.1), True)

        gu = init_w((N_EXP, 2 * D_FF, H), 0.08)
        dn = init_w((N_EXP, H, D_FF), 0.08)
        w[lp + "mlp.experts.gate_up_proj"] = gu
        w[lp + "mlp.experts.down_proj"] = dn
        sf[lp + "mlp.experts.gate_up_proj"] = ("BF16", gu.shape, f32_to_bf16_bytes(gu))
        sf[lp + "mlp.experts.down_proj"] = ("BF16", dn.shape, f32_to_bf16_bytes(dn))

    wmap = _write_safetensors(model_dir / "model.safetensors", sf)
    (model_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
    return cfg, w


def reference_forward_sequence(cfg: dict, w: dict[str, np.ndarray], tokens: list[int]) -> list[np.ndarray]:
    """Pure Python/NumPy FP32 exact reference matching Qwen4 math."""
    tc = cfg["text_config"]
    H = tc["hidden_size"]
    HC = tc["hc_count"]
    N_L = tc["num_hidden_layers"]
    D_FF = tc["moe_intermediate_size"]
    TOP_K = tc["num_experts_per_tok"]
    eps = tc["rms_norm_eps"]
    theta = tc["rope_parameters"]["rope_theta"]
    rot_dim = int(tc["head_dim"] * tc["partial_rotary_factor"])
    eos = tc["eos_token_id"]

    L_NK, L_NV = tc["linear_num_key_heads"], tc["linear_num_value_heads"]
    L_HKD, L_HVD, L_CONV = tc["linear_key_head_dim"], tc["linear_value_head_dim"], tc["linear_conv_kernel_dim"]
    q_dim, v_dim = L_NK * L_HKD, L_NV * L_HVD
    conv_dim = 2 * q_dim + v_dim

    N_H, N_KV, H_DIM = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    IDX_NH, IDX_DIM, IDX_RATIO, IDX_BUDGET = (
        tc["indexer_n_heads"], tc["indexer_head_dim"], tc["indexer_compress_ratio"], tc["indexer_budget"]
    )
    PLE_K, NGRAM_SZ = tc["ple_conv_kernel_size"], tc["ngram_size"]

    ple_hist = np.zeros((HC * H, (PLE_K - 1) * NGRAM_SZ), dtype=np.float32)
    gdn_conv = [np.zeros((conv_dim, L_CONV - 1), dtype=np.float32) for _ in range(3)]
    gdn_S = [np.zeros((L_NV, L_HVD, L_HKD), dtype=np.float32) for _ in range(3)]
    qsa_k, qsa_v, idx_k_raw, idx_k_pool = [], [], [], []

    mults = w["model.language_model.layers.1.ple.ple_embedding.layer_multipliers"]
    offs = w["model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"]
    vocs = w["model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"]
    ple_table = w["ple.table"]

    def hc_mix(res_hc: np.ndarray, prefix: str) -> tuple[np.ndarray, np.ndarray | None]:
        wn = w[prefix + ".hc_norm.weight"]
        xn = np.stack([_rms_norm(res_hc[s], wn[s], eps, True) for s in range(HC)], axis=0).reshape(-1)
        lo = _silu((w[prefix + ".input_mix_weight_down.weight"] @ xn) / HC)
        gate = w[prefix + ".input_mix_weight_up.weight"] @ lo
        gated = (xn * _sigmoid(gate)).reshape(HC, H)
        mixed = np.mean(gated, axis=0)
        inj_k = prefix + ".block_inject_weight.weight"
        inj = (w[inj_k] @ xn) / HC if inj_k in w else None
        return mixed, inj

    logits_steps: list[np.ndarray] = []
    for pos, tok in enumerate(tokens):
        res_hc = np.tile(w["model.language_model.embed_tokens.weight"][tok], (HC, 1)).copy()

        # PLE rows for pos
        ctx = [tok, 0, 0]
        cut = False
        for s in (1, 2):
            pred = tokens[pos - s] if pos >= s else -1
            cut = cut or (pred < 0) or (pred == eos)
            ctx[s] = eos if cut else pred
        ple_rows = []
        for n in (2, 3):
            mixed_h = int(ctx[0]) * int(mults[0])
            for j in range(1, n):
                mixed_h ^= int(ctx[j]) * int(mults[j])
            for g in range(8):
                hi = (n - 2) * 8 + g
                ple_rows.append(int((mixed_h & 0xFFFFFFFFFFFFFFFF) % int(vocs[hi]) + int(offs[hi])))
        ple_emb = ple_table[ple_rows].reshape(-1)

        for l in range(N_L):
            lp = f"model.language_model.layers.{l}."
            if l == 1:
                key = (w[lp + "ple.key_proj.weight"] @ ple_emb).reshape(HC, H)
                val = w[lp + "ple.value_proj.weight"] @ ple_emb
                nk_w = w[lp + "ple.norm_key.weight"]
                nq_w = w[lp + "ple.norm_query.weight"]
                nc_w = w[lp + "ple.norm_conv.weight"]
                gated = np.zeros((HC, H), dtype=np.float32)
                for s in range(HC):
                    kn = _rms_norm(key[s], nk_w[s], eps, True)
                    qn = _rms_norm(res_hc[s], nq_w[s], eps, True)
                    d = float(np.dot(kn, qn)) / math.sqrt(H)
                    g = _sigmoid(math.copysign(math.sqrt(max(abs(d), 1e-6)), d))
                    gated[s] = val * g
                normed = np.stack([_rms_norm(gated[s], nc_w[s], eps, True) for s in range(HC)], axis=0).reshape(-1)
                cw = w[lp + "ple.conv1d.weight"].reshape(HC * H, PLE_K)
                conv_acc = cw[:, PLE_K - 1] * normed
                for k in range(PLE_K - 1):
                    conv_acc += cw[:, k] * ple_hist[:, k * NGRAM_SZ]
                conv_out = _silu(conv_acc).reshape(HC, H)
                ple_hist[:, :-1] = ple_hist[:, 1:]
                ple_hist[:, -1] = normed
                res_hc = res_hc + gated + conv_out

            mixed, inj = hc_mix(res_hc, lp + "attn_hyper_connection")
            if l < 3:
                qkv = w[lp + "linear_attn.in_proj_qkv.weight"] @ mixed
                z = (w[lp + "linear_attn.in_proj_z.weight"] @ mixed).reshape(L_NV, L_HVD)
                a = w[lp + "linear_attn.in_proj_a.weight"] @ mixed
                b = w[lp + "linear_attn.in_proj_b.weight"] @ mixed
                cw = w[lp + "linear_attn.conv1d.weight"].reshape(conv_dim, L_CONV)
                conv_acc = cw[:, L_CONV - 1] * qkv
                for k in range(L_CONV - 1):
                    conv_acc += cw[:, k] * gdn_conv[l][:, k]
                gdn_conv[l][:, :-1] = gdn_conv[l][:, 1:]
                gdn_conv[l][:, -1] = qkv
                cout = _silu(conv_acc)
                q_c = cout[:q_dim].reshape(L_NK, L_HKD)
                k_c = cout[q_dim : 2 * q_dim].reshape(L_NK, L_HKD)
                v_c = cout[2 * q_dim :].reshape(L_NV, L_HVD)
                for hk in range(L_NK):
                    q_c[hk] = _l2_norm(q_c[hk], eps) / math.sqrt(L_HKD)
                    k_c[hk] = _l2_norm(k_c[hk], eps)
                beta = _sigmoid(b)
                decay = np.exp(-np.exp(w[lp + "linear_attn.A_log"]) * _softplus(a + w[lp + "linear_attn.dt_bias"]))
                v_per_k = L_NV // L_NK
                norm_w = w[lp + "linear_attn.norm.weight"]
                fout = np.zeros((L_NV, L_HVD), dtype=np.float32)
                for hv in range(L_NV):
                    hk = hv // v_per_k
                    gdn_S[l][hv] *= decay[hv]
                    pred = gdn_S[l][hv] @ k_c[hk]
                    delta = beta[hv] * (v_c[hv] - pred)
                    gdn_S[l][hv] += delta[:, None] * k_c[hk][None, :]
                    raw = gdn_S[l][hv] @ q_c[hk]
                    fout[hv] = _rms_norm(raw, norm_w, eps, False) * _sigmoid(z[hv])
                attn_out = w[lp + "linear_attn.out_proj.weight"] @ fout.reshape(-1)
            else:
                qk_i = w[lp + "self_attn.indexer.index_qk_proj.weight"] @ mixed
                qi = qk_i[: IDX_NH * IDX_DIM].reshape(IDX_NH, IDX_DIM)
                idx_k_raw.append(qk_i[IDX_NH * IDX_DIM :])
                idx_rot = min(rot_dim, IDX_DIM)
                for h in range(IDX_NH):
                    qi[h] = _partial_rope_neox(_rms_norm(qi[h], w[lp + "self_attn.indexer.q_layernorm.weight"], eps, True), idx_rot, pos, theta)
                if (pos + 1) % IDX_RATIO == 0:
                    blk_s = (pos + 1) - IDX_RATIO
                    pm = np.mean(np.stack(idx_k_raw[blk_s : pos + 1], axis=0), axis=0)
                    pm = _partial_rope_neox(_rms_norm(pm, w[lp + "self_attn.indexer.k_layernorm.weight"], eps, True), idx_rot, blk_s, theta)
                    idx_k_pool.append(pm)
                n_blk = (pos + 1) // IDX_RATIO
                max_blk = IDX_BUDGET // IDX_RATIO
                if n_blk <= max_blk:
                    sel = list(range(pos + 1))
                else:
                    sc = [
                        (sum(max(0.0, float(np.dot(qi[h], idx_k_pool[p]))) for h in range(IDX_NH)) / math.sqrt(IDX_DIM), p)
                        for p in range(n_blk)
                    ]
                    sc.sort(key=lambda x: -x[0])
                    sel = sorted([p * IDX_RATIO + m for _, p in sc[:max_blk] for m in range(IDX_RATIO)] + list(range(n_blk * IDX_RATIO, pos + 1)))

                qf = (w[lp + "self_attn.q_proj.weight"] @ mixed).reshape(N_H, 2, H_DIM)
                kc = (w[lp + "self_attn.k_proj.weight"] @ mixed).reshape(N_KV, H_DIM)
                vc = (w[lp + "self_attn.v_proj.weight"] @ mixed).reshape(N_KV, H_DIM)
                qh = np.stack([_partial_rope_neox(_rms_norm(qf[h, 0], w[lp + "self_attn.q_norm.weight"], eps, True), rot_dim, pos, theta) for h in range(N_H)])
                kc = np.stack([_partial_rope_neox(_rms_norm(kc[hk], w[lp + "self_attn.k_norm.weight"], eps, True), rot_dim, pos, theta) for hk in range(N_KV)])
                qsa_k.append(kc)
                qsa_v.append(vc)
                aout = np.zeros((N_H, H_DIM), dtype=np.float32)
                for h in range(N_H):
                    hk = h // (N_H // N_KV)
                    sc = np.array([float(np.dot(qh[h], qsa_k[t][hk])) / math.sqrt(H_DIM) for t in sel])
                    pr = _softmax(sc)
                    for si, t in enumerate(sel):
                        aout[h] += pr[si] * qsa_v[t][hk]
                    aout[h] *= _sigmoid(qf[h, 1])
                attn_out = w[lp + "self_attn.o_proj.weight"] @ aout.reshape(-1)

            res_hc = res_hc + (2.0 * _sigmoid(inj))[:, None] * attn_out[None, :]
            fmixed, finj = hc_mix(res_hc, lp + "mlp_hyper_connection")

            rp = _softmax(w[lp + "mlp.gate.weight"] @ fmixed)
            top = np.argsort(-rp)[:TOP_K]
            rw = rp[top] / np.sum(rp[top])
            gu_all = w[lp + "mlp.experts.gate_up_proj"]
            dn_all = w[lp + "mlp.experts.down_proj"]
            fout = np.zeros(H, dtype=np.float32)
            for idx_e, weight_e in zip(top, rw):
                eg = gu_all[idx_e, :D_FF, :] @ fmixed
                eu = gu_all[idx_e, D_FF:, :] @ fmixed
                ed = dn_all[idx_e] @ (_silu(eg) * eu)
                fout += weight_e * ed
            sg = w[lp + "mlp.shared_expert.gate_proj.weight"] @ fmixed
            su = w[lp + "mlp.shared_expert.up_proj.weight"] @ fmixed
            sd = w[lp + "mlp.shared_expert.down_proj.weight"] @ (_silu(sg) * su)
            ss = _sigmoid(float((w[lp + "mlp.shared_expert_gate.weight"] @ fmixed)[0]))
            fout += ss * sd
            res_hc = res_hc + (2.0 * _sigmoid(finj))[:, None] * fout[None, :]

        head_mix, _ = hc_mix(res_hc, "model.language_model.hyper_connection_mixer")
        logits_steps.append(w["lm_head.weight"] @ head_mix)

    return logits_steps


def build_quantized_reference_weights(w: dict[str, np.ndarray], dense_quant_str: str) -> dict[str, np.ndarray]:
    """Mirror .q4e quantization (Q8_ROW embed/engram, Q4_0 bitsliced experts, Q8_0/Q4_0 backbone)."""
    wq: dict[str, np.ndarray] = {}
    for k, v in w.items():
        if k in ("ple.table", "model.language_model.embed_tokens.weight"):
            raw, _ = quantize_q8_row(v)
            wq[k] = dequantize_q8_row(raw, v.shape[0], v.shape[1])
        elif ".mlp.experts." in k:
            out_e = np.empty_like(v)
            for e in range(v.shape[0]):
                if "gate_up_proj" in k:
                    d_ff = v.shape[1] // 2
                    for sub_i, sub in enumerate((v[e, :d_ff], v[e, d_ff:])):
                        s, hi, lo, _ = quantize_q4_0_bitsliced(sub)
                        dq = dequantize_q4_0_bitsliced(s, hi, lo, sub.size).reshape(sub.shape)
                        if sub_i == 0:
                            out_e[e, :d_ff] = dq
                        else:
                            out_e[e, d_ff:] = dq
                else:
                    s, hi, lo, _ = quantize_q4_0_bitsliced(v[e])
                    out_e[e] = dequantize_q4_0_bitsliced(s, hi, lo, v[e].size).reshape(v[e].shape)
            wq[k] = out_e
        elif k == "lm_head.weight" or (not _should_keep_f32_in_backbone(k) and v.ndim == 2 and min(v.shape) >= 64):
            bf16_v = bf16_bytes_to_f32(f32_to_bf16_bytes(v), v.shape)
            if k == "lm_head.weight" or "input_mix_weight_" in k or dense_quant_str == "q8_0":
                wq[k] = dequantize_q8_0(quantize_q8_0(bf16_v), v.size).reshape(v.shape)
            else:
                wq[k] = dequantize_q4_0(quantize_q4_0(bf16_v), v.size).reshape(v.shape)
        else:
            wq[k] = v.copy()
    return wq


def detect_online_adb_serial() -> str | None:
    res = subprocess.run(["adb", "devices"], capture_output=True, text=True)
    if res.returncode != 0:
        return None
    for line in res.stdout.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device":
            return parts[0]
    return None


def run_adb(serial: str, args: list[str]) -> str:
    res = subprocess.run(["adb", "-s", serial] + args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"adb {args} failed ({res.returncode}):\n{res.stdout}\n{res.stderr}")
    return res.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify q4elite against Python FP32 reference")
    parser.add_argument("--serial", type=str, default=None, help="ADB device serial (auto-detect if omitted)")
    parser.add_argument("--offline", action="store_true", help="Run offline FP32 reference & .q4e conversion checks only")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]
    bin_path = repo / "build" / "android-arm64" / "q4elite"
    assert bin_path.is_file(), f"Missing {bin_path}"

    serial = None if args.offline else (args.serial or detect_online_adb_serial())

    rng = np.random.default_rng(777)
    tmp = Path(tempfile.mkdtemp(prefix="q4e_dev_verify_"))
    try:
        m_dir = tmp / "hf_mini"
        o_q8 = tmp / "q4e_q8dense"
        o_q4 = tmp / "q4e_q4dense"
        cfg, w = build_exact_topology_model(m_dir, rng)

        # 6 prompt tokens (triggers K-pool block=4 + 2 tail + PLE conv history!) + 2 decode tokens
        prompt_toks = [11, 25, 37, 42, 55, 63]
        ref_logits = reference_forward_sequence(cfg, w, prompt_toks)
        tok_d1 = int(np.argmax(ref_logits[-1]))
        ref_d1 = reference_forward_sequence(cfg, w, prompt_toks + [tok_d1])[-1]
        tok_d2 = int(np.argmax(ref_d1))
        ref_d2 = reference_forward_sequence(cfg, w, prompt_toks + [tok_d1, tok_d2])[-1]

        for name, vec in [("prefill", ref_logits[-1]), ("decode1", ref_d1), ("decode2", ref_d2)]:
            assert np.all(np.isfinite(vec)), f"Non-finite reference logits at {name}"
            assert float(np.std(vec)) > 1e-4, f"Degenerate zero reference logits at {name}"
        print(f"[PASS] Python FP32 reference forward (6 prefill + 2 decode): finite, std={float(np.std(ref_logits[-1])):.4f}, top1={tok_d1}")

        m_q8 = convert_checkpoint(m_dir, o_q8, engram_dtype_str="q8_row128", dense_quant_str="q8_0", lm_head_quant_str="q8_0")
        m_q4 = convert_checkpoint(m_dir, o_q4, engram_dtype_str="q8_row128", dense_quant_str="q4_0", lm_head_quant_str="q8_0")
        assert (o_q8 / "qwen4_backbone.q4e").is_file() and (o_q8 / "qwen4_experts.q4e").is_file()
        assert (o_q4 / "qwen4_engram.q4e").is_file() and (o_q4 / "qwen4_embed.q4e").is_file()
        print(f"[PASS] .q4e conversion verified: Q8_backbone={m_q8['files']['backbone']['total_bytes']}B, "
              f"Q4_experts={m_q4['files']['experts']['total_bytes']}B")

        if serial is None:
            print("[OFFLINE PASS] No authorized ADB device (or --offline passed); skipping on-device execution.")
            return

        print(f"Running on-device verification on ADB serial={serial} ...")
        run_adb(serial, ["shell", "rm -rf /data/local/tmp/q4test && mkdir -p /data/local/tmp/q4test/q8 /data/local/tmp/q4test/q4"])
        run_adb(serial, ["push", str(bin_path), "/data/local/tmp/q4test/q4elite"])
        run_adb(serial, ["shell", "chmod 755 /data/local/tmp/q4test/q4elite"])

        for sub, local_dir in [("q8", o_q8), ("q4", o_q4)]:
            for p in local_dir.iterdir():
                run_adb(serial, ["push", str(p), f"/data/local/tmp/q4test/{sub}/{p.name}"])

        tok_csv = ",".join(str(t) for t in prompt_toks)

        # 1. Run Q8-dense mode (tight numerical equivalence check against exact dequantized .q4e weights & FP32)
        out_q8 = run_adb(serial, ["shell", f"/data/local/tmp/q4test/q4elite --model-dir /data/local/tmp/q4test/q8 --tokens {tok_csv} --max-tokens 2 --hobbit-thresh 0 --dump-logits /data/local/tmp/q4test/logits_q8.bin"])
        print("--- Device Output (Q8-dense, full cache) ---\n" + out_q8)
        run_adb(serial, ["pull", "/data/local/tmp/q4test/logits_q8.bin", str(tmp / "logits_q8.bin")])
        dev_q8 = np.fromfile(tmp / "logits_q8.bin", dtype=np.float32).reshape(3, 512)
        gen_q8 = [int(x) for x in out_q8.splitlines()[0].split()]
        assert len(gen_q8) == 2, f"Expected 2 generated tokens, got {gen_q8}"
        w_q8_ref = build_quantized_reference_weights(w, "q8_0")
        ref_q8_seq = reference_forward_sequence(cfg, w_q8_ref, prompt_toks + gen_q8)
        ref_fp_seq = reference_forward_sequence(cfg, w, prompt_toks + gen_q8)
        c_qref = [_cos_sim(ref_q8_seq[5 + i], dev_q8[i]) for i in range(3)]
        c_fp32 = [_cos_sim(ref_fp_seq[5 + i], dev_q8[i]) for i in range(3)]
        exp_q8_gen = [int(np.argmax(ref_q8_seq[5])), int(np.argmax(ref_q8_seq[6]))]
        print(f"[Q8-dense on device] gen={gen_q8} (quant_ref={exp_q8_gen})")
        print(f"  vs .q4e quant_ref: prefill={c_qref[0]:.5f}, decode1={c_qref[1]:.5f}, decode2={c_qref[2]:.5f}")
        print(f"  vs FP32 unquant:   prefill={c_fp32[0]:.5f}, decode1={c_fp32[1]:.5f}, decode2={c_fp32[2]:.5f}")
        assert min(c_qref) > 0.995, f"Q8-dense vs quant_ref cosine too low: {c_qref}"
        assert min(c_fp32) > 0.97, f"Q8-dense vs FP32 cosine too low: {c_fp32}"
        assert gen_q8 == exp_q8_gen, f"Greedy token mismatch Q8-dense: {gen_q8} vs {exp_q8_gen}"

        # 2a. Run Q4-dense mode with forced O_DIRECT cold misses (--expert-cache-mb 0, --hobbit-thresh 0)
        out_q4 = run_adb(serial, ["shell", f"/data/local/tmp/q4test/q4elite --model-dir /data/local/tmp/q4test/q4 --tokens {tok_csv} --max-tokens 2 --expert-cache-mb 0 --hobbit-thresh 0 --dump-logits /data/local/tmp/q4test/logits_q4.bin"])
        print("--- Device Output (Q4-dense + O_DIRECT cold misses) ---\n" + out_q4)
        assert "hit=0.0%" in out_q4, "Expected zero cache hits with --expert-cache-mb 0"
        run_adb(serial, ["pull", "/data/local/tmp/q4test/logits_q4.bin", str(tmp / "logits_q4.bin")])
        dev_q4 = np.fromfile(tmp / "logits_q4.bin", dtype=np.float32).reshape(3, 512)
        gen_q4 = [int(x) for x in out_q4.splitlines()[0].split()]
        w_q4_ref = build_quantized_reference_weights(w, "q4_0")
        ref_q4_seq = reference_forward_sequence(cfg, w_q4_ref, prompt_toks + gen_q4)
        cq_ref = [_cos_sim(ref_q4_seq[5 + i], dev_q4[i]) for i in range(3)]
        print(f"[Q4-dense cold O_DIRECT] gen={gen_q4} cos_vs_quant_ref=({cq_ref[0]:.5f}, {cq_ref[1]:.5f}, {cq_ref[2]:.5f})")
        assert min(cq_ref) > 0.99, f"Q4-dense vs quant_ref cosine too low: {cq_ref}"

        # 2b. Run Q4-dense mode with forced O_DIRECT cold misses + HOBBIT 2-bit fallback!
        out_hob = run_adb(serial, ["shell", f"/data/local/tmp/q4test/q4elite --model-dir /data/local/tmp/q4test/q4 --tokens {tok_csv} --max-tokens 2 --expert-cache-mb 0 --hobbit-thresh 0.45 --dump-logits /data/local/tmp/q4test/logits_hob.bin"])
        print("--- Device Output (Q4-dense + O_DIRECT + HOBBIT 2-bit) ---\n" + out_hob)
        run_adb(serial, ["pull", "/data/local/tmp/q4test/logits_hob.bin", str(tmp / "logits_hob.bin")])
        dev_hob = np.fromfile(tmp / "logits_hob.bin", dtype=np.float32).reshape(3, 512)
        assert np.all(np.isfinite(dev_hob)) and float(np.std(dev_hob)) > 1e-4
        import re
        m2b = re.search(r"miss_2b=(\d+)", out_hob)
        assert m2b and int(m2b.group(1)) > 0, f"Expected HOBBIT 2-bit cold misses > 0, got: {out_hob}"
        chob0 = _cos_sim(ref_q4_seq[5], dev_hob[0])
        print(f"[Q4-dense + HOBBIT 2-bit (miss_2b={m2b.group(1)})] cos_prefill_vs_Q4={chob0:.5f}")
        assert chob0 > 0.85, f"HOBBIT 2-bit prefill cosine too low: {chob0}"

        # 3. Smoke test real tiktoken.model on device!
        tik_src = repo / "docs" / "upstream_refs" / "qwen4_hf" / "tiktoken.model"
        tok_cfg_src = repo / "docs" / "upstream_refs" / "qwen4_hf" / "tokenizer_config.json"
        if tik_src.is_file():
            run_adb(serial, ["push", str(tik_src), "/data/local/tmp/q4test/q4/tiktoken.model"])
            run_adb(serial, ["push", str(tok_cfg_src), "/data/local/tmp/q4test/q4/tokenizer_config.json"])
            out_tok = run_adb(serial, ["shell", "/data/local/tmp/q4test/q4elite --model-dir /data/local/tmp/q4test/q4 --test-tokenizer '<|im_start|>user Hello q4elite! こんにちは<|im_end|>'" ])
            print("--- Device Tiktoken BPE Test ---\n" + out_tok)
            assert "Roundtrip match=YES" in out_tok

        print("ALL ON-DEVICE VERIFICATION TESTS PASSED!")
    finally:
        if serial is not None:
            subprocess.run(["adb", "-s", serial, "shell", "rm -rf /data/local/tmp/q4test"], check=False)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
