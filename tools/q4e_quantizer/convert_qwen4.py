#!/usr/bin/env python3
"""Zero-dependency (stdlib + numpy) streaming converter from Qwen4 HF safetensors to .q4e v1."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from q4e_schema import (
    DISK_ALIGN,
    DType,
    FLAG_FROM_FP8_SOURCE,
    FLAG_NORMS_RAW_HF,
    FLAG_V_ORDER_HF_GROUPED,
    FileKind,
    align_up,
    pack_backbone_header,
    pack_common_header,
    pack_embed_header,
    pack_engram_header,
    pack_experts_header,
    pack_tensor_entry,
)
from quant_ops import (
    f32_to_bf16_bytes,
    quantize_q4_0,
    quantize_q4_0_bitsliced,
    quantize_q8_0,
    quantize_q8_row,
)
from safetensors_stream import StreamingSafetensorsIndex


def _load_merged_text_config(model_dir: Path) -> tuple[dict, dict, bytes]:
    cfg_path = model_dir / "config.json"
    raw_bytes = cfg_path.read_bytes()
    top = json.loads(raw_bytes.decode("utf-8"))
    tc = dict(top)
    if "text_config" in top and isinstance(top["text_config"], dict):
        tc.update(top["text_config"])
    return top, tc, raw_bytes


def _is_fp8_model(top_cfg: dict, idx: StreamingSafetensorsIndex) -> tuple[bool, tuple[int, int]]:
    qc = top_cfg.get("quantization_config") or {}
    if qc.get("quant_method") == "fp8":
        wbs = qc.get("weight_block_size", [128, 128])
        return True, (int(wbs[0]), int(wbs[1]))
    for m in idx.tensors.values():
        if m.dtype == "F8_E4M3":
            return True, (128, 128)
    return False, (128, 128)


def _find_scale_key(idx: StreamingSafetensorsIndex, weight_name: str) -> str | None:
    if weight_name.endswith(".weight"):
        cand = weight_name[: -len(".weight")] + ".weight_scale_inv"
        if cand in idx:
            return cand
        cand2 = weight_name + "_scale_inv"
        if cand2 in idx:
            return cand2
    return None


def _should_keep_f32_in_backbone(name: str) -> bool:
    if any(
        s in name
        for s in (
            ".A_log",
            ".dt_bias",
            ".conv1d.",
            "norm.weight",
            "hc_norm",
            "_layernorm",
            "block_inject_weight",
            ".mlp.gate.weight",
            ".shared_expert_gate.weight",
            ".ple_embedding.layer_multipliers",
            ".ple_embedding.ngram_heads_offsets",
            ".ple_embedding.ngram_heads_vocab_sizes",
        )
    ):
        return True
    return False


def _backbone_tensor_dtype(
    name: str, shape: tuple[int, ...], dense_quant: DType, lm_head_quant: DType
) -> DType:
    if name == "lm_head.weight":
        return lm_head_quant
    if "input_mix_weight_" in name:
        return DType.Q8_0
    if _should_keep_f32_in_backbone(name):
        return DType.F32
    if len(shape) == 2 and min(shape) >= 64:
        return dense_quant
    return DType.F32


def convert_backbone(
    idx: StreamingSafetensorsIndex,
    out_path: Path,
    tc: dict,
    cfg_raw: bytes,
    flags: int,
    block_size: tuple[int, int],
    dense_quant: DType,
    lm_head_quant: DType,
) -> dict:
    # Filter to text decoder backbone weights only
    selected: list[str] = []
    for name in sorted(idx.tensors):
        if name.startswith("model.visual.") or name.startswith("mtp."):
            continue
        if name.endswith((".weight_scale_inv", ".weight_scale")):
            continue
        if name == "model.language_model.embed_tokens.weight":
            continue
        if ".mlp.experts." in name:
            continue
        if ".ngram_embedding.shard_" in name:
            continue
        if any(
            name.endswith(s)
            for s in (
                ".ple_embedding.layer_multipliers",
                ".ple_embedding.ngram_heads_offsets",
                ".ple_embedding.ngram_heads_vocab_sizes",
            )
        ):
            continue
        selected.append(name)

    num_tensors = len(selected)
    cfg_offset = 128
    cfg_padded = align_up(len(cfg_raw), 64)
    table_offset = cfg_offset + cfg_padded
    table_bytes = num_tensors * 160
    header_bytes = align_up(table_offset + table_bytes, DISK_ALIGN)

    entries: list[bytes] = []
    tensor_summary: dict[str, dict] = {}
    cur_rel_off = 0

    with open(out_path, "wb") as f:
        f.write(b"\x00" * header_bytes)
        for name in selected:
            m = idx.meta(name)
            dtype = _backbone_tensor_dtype(name, m.shape, dense_quant, lm_head_quant)
            scale_key = _find_scale_key(idx, name)
            arr = idx.read_tensor_f32(name, scale_name=scale_key, block_size=block_size)

            if dtype == DType.F32:
                raw_out = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
            elif dtype == DType.Q8_0:
                raw_out = quantize_q8_0(arr)
            elif dtype == DType.Q4_0:
                raw_out = quantize_q4_0(arr)
            else:
                raise ValueError(f"Unexpected backbone dtype {dtype}")

            align = DISK_ALIGN if name == "lm_head.weight" else 64
            aligned_rel = align_up(cur_rel_off, align)
            if aligned_rel > cur_rel_off:
                f.write(b"\x00" * (aligned_rel - cur_rel_off))
            f.write(raw_out)
            abs_off = header_bytes + aligned_rel
            entries.append(pack_tensor_entry(name, dtype, m.shape, abs_off, len(raw_out)))
            tensor_summary[name] = {
                "dtype": dtype.name,
                "shape": list(m.shape),
                "bytes": len(raw_out),
            }
            cur_rel_off = aligned_rel + len(raw_out)

        payload_bytes = cur_rel_off
        f.seek(0)
        f.write(
            pack_common_header(
                FileKind.BACKBONE,
                header_bytes,
                payload_bytes,
                int(tc["hidden_size"]),
                int(tc["num_hidden_layers"]),
                int(tc["num_experts"]),
                int(tc["moe_intermediate_size"]),
                int(tc["vocab_size"]),
                flags,
            )
        )
        f.write(pack_backbone_header(num_tensors, len(cfg_raw), cfg_offset, table_offset))
        f.seek(cfg_offset)
        f.write(cfg_raw)
        f.seek(table_offset)
        f.write(b"".join(entries))

    return {
        "file": out_path.name,
        "num_tensors": num_tensors,
        "header_bytes": header_bytes,
        "payload_bytes": payload_bytes,
        "total_bytes": header_bytes + payload_bytes,
        "tensors": tensor_summary,
    }


def _pad_bytes_to_4k(data: bytes, target_size: int) -> bytes:
    if len(data) > target_size:
        raise ValueError(f"Data length {len(data)} exceeds padded target {target_size}")
    if len(data) == target_size:
        return data
    return data + b"\x00" * (target_size - len(data))


def convert_experts(
    idx: StreamingSafetensorsIndex,
    out_path: Path,
    tc: dict,
    flags: int,
    block_size: tuple[int, int],
    workers: int = 8,
) -> dict:
    n_layers = int(tc["num_hidden_layers"])
    n_experts = int(tc["num_experts"])
    hidden = int(tc["hidden_size"])
    d_ff = int(tc["moe_intermediate_size"])

    gate_numel = d_ff * hidden
    up_numel = d_ff * hidden
    down_numel = hidden * d_ff
    gate_blocks = (gate_numel + 31) // 32
    up_blocks = (up_numel + 31) // 32
    down_blocks = (down_numel + 31) // 32
    total_blocks = gate_blocks + up_blocks + down_blocks

    raw_slice0 = total_blocks * 2 + total_blocks * 8
    raw_slice1 = total_blocks * 8
    slice0_bytes = align_up(raw_slice0, DISK_ALIGN)
    slice1_bytes = align_up(raw_slice1, DISK_ALIGN)
    expert_stride = slice0_bytes + slice1_bytes
    header_bytes = DISK_ALIGN
    payload_bytes = n_layers * n_experts * expert_stride

    t_start = time.perf_counter()
    with open(out_path, "wb") as f, ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        f.write(
            pack_common_header(
                FileKind.EXPERTS,
                header_bytes,
                payload_bytes,
                hidden,
                n_layers,
                n_experts,
                d_ff,
                int(tc["vocab_size"]),
                flags,
            )
        )
        f.write(
            pack_experts_header(
                expert_stride,
                slice0_bytes,
                slice1_bytes,
                total_blocks,
                gate_blocks,
                up_blocks,
                down_blocks,
            )
        )
        f.write(b"\x00" * (header_bytes - 128))

        batch_sz = max(16, min(32, workers * 4))
        for layer in range(n_layers):
            fused_gu = f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"
            fused_dn = f"model.language_model.layers.{layer}.mlp.experts.down_proj"
            is_fused = fused_gu in idx and fused_dn in idx
            fused_gu_scale = _find_scale_key(idx, fused_gu) if is_fused else None
            fused_dn_scale = _find_scale_key(idx, fused_dn) if is_fused else None

            def quantize_one(e: int) -> tuple[bytes, bytes]:
                if is_fused:
                    gu = idx.read_axis0_slice_f32(
                        fused_gu, e, e + 1, scale_name=fused_gu_scale, block_size=block_size
                    )[0]
                    if gu.shape[0] != 2 * d_ff:
                        raise ValueError(f"Unexpected {fused_gu} slice shape {gu.shape}")
                    # Verified from llama.cpp conversion/qwen.py: first half = gate, second half = up
                    gate_mat = gu[:d_ff, :]
                    up_mat = gu[d_ff:, :]
                    down_mat = idx.read_axis0_slice_f32(
                        fused_dn, e, e + 1, scale_name=fused_dn_scale, block_size=block_size
                    )[0]
                else:
                    g_name = f"model.language_model.layers.{layer}.mlp.experts.{e}.gate_proj.weight"
                    u_name = f"model.language_model.layers.{layer}.mlp.experts.{e}.up_proj.weight"
                    d_name = f"model.language_model.layers.{layer}.mlp.experts.{e}.down_proj.weight"
                    gate_mat = idx.read_tensor_f32(
                        g_name, scale_name=_find_scale_key(idx, g_name), block_size=block_size
                    )
                    up_mat = idx.read_tensor_f32(
                        u_name, scale_name=_find_scale_key(idx, u_name), block_size=block_size
                    )
                    down_mat = idx.read_tensor_f32(
                        d_name, scale_name=_find_scale_key(idx, d_name), block_size=block_size
                    )

                s_g, hi_g, lo_g, _ = quantize_q4_0_bitsliced(gate_mat)
                s_u, hi_u, lo_u, _ = quantize_q4_0_bitsliced(up_mat)
                s_d, hi_d, lo_d, _ = quantize_q4_0_bitsliced(down_mat)

                slice0 = _pad_bytes_to_4k(s_g + s_u + s_d + hi_g + hi_u + hi_d, slice0_bytes)
                slice1 = _pad_bytes_to_4k(lo_g + lo_u + lo_d, slice1_bytes)
                return slice0, slice1

            for b0 in range(0, n_experts, batch_sz):
                b1 = min(b0 + batch_sz, n_experts)
                results = pool.map(quantize_one, range(b0, b1))
                for slice0, slice1 in results:
                    f.write(slice0)
                    f.write(slice1)

            if n_experts >= 64:
                print(
                    f"[experts] layer {layer + 1}/{n_layers} elapsed={time.perf_counter() - t_start:.1f}s",
                    flush=True,
                )

    return {
        "file": out_path.name,
        "num_experts_total": n_layers * n_experts,
        "slice0_bytes": slice0_bytes,
        "slice1_bytes": slice1_bytes,
        "expert_stride_bytes": expert_stride,
        "total_bytes": header_bytes + payload_bytes,
    }


def convert_engram(
    idx: StreamingSafetensorsIndex,
    out_path: Path,
    tc: dict,
    flags: int,
    row_dtype: DType,
    workers: int = 8,
) -> dict | None:
    ple_ids = tc.get("ple_layer_ids") or []
    if not ple_ids:
        return None
    # config.json ple_layer_ids is 1-based -> 0-based decoder layer index
    ple_layer_idx = int(ple_ids[0]) - 1
    prefix = f"model.language_model.layers.{ple_layer_idx}.ple.ple_embedding"

    mults = idx.read_int64(f"{prefix}.layer_multipliers").tolist()
    offsets = idx.read_int64(f"{prefix}.ngram_heads_offsets").tolist()
    vocabs = idx.read_int64(f"{prefix}.ngram_heads_vocab_sizes").tolist()

    scale_key = f"{prefix}.ngram_embedding.weight_scale"
    scalar_scale: float | None = None
    if scale_key in idx:
        scalar_scale = float(idx.read_tensor_f32(scale_key).reshape(-1)[0])

    n_parts = int(tc["split_ngram_parts"])
    shard_names = [f"{prefix}.ngram_embedding.shard_{i}.weight" for i in range(n_parts)]
    row_dim = int(idx.meta(shard_names[0]).shape[1])
    if row_dtype == DType.Q8_ROW128:
        row_stride = align_up(4 + row_dim, 8)
    elif row_dtype == DType.BF16:
        row_stride = row_dim * 2
    else:
        raise ValueError(f"Unsupported engram row dtype: {row_dtype}")

    total_rows = sum(int(idx.meta(s).shape[0]) for s in shard_names)
    header_bytes = DISK_ALIGN
    payload_bytes = total_rows * row_stride

    eos = tc.get("eos_token_id")
    eos_id = int(eos[-1]) if isinstance(eos, list) else int(eos)
    img_id = int(tc.get("image_token_id") or 0)
    ngram_size = int(tc["ngram_size"])
    heads_per_ngram = int(tc["heads_per_ngram"])
    num_heads = (ngram_size - 1) * heads_per_ngram

    with open(out_path, "wb") as f:
        f.write(
            pack_common_header(
                FileKind.ENGRAM,
                header_bytes,
                payload_bytes,
                int(tc["hidden_size"]),
                int(tc["num_hidden_layers"]),
                int(tc["num_experts"]),
                int(tc["moe_intermediate_size"]),
                int(tc["vocab_size"]),
                flags,
            )
        )
        f.write(
            pack_engram_header(
                ple_layer_idx=ple_layer_idx,
                ngram_size=ngram_size,
                heads_per_ngram=heads_per_ngram,
                num_heads=num_heads,
                row_dim=row_dim,
                row_dtype=row_dtype,
                row_stride_bytes=row_stride,
                eos_token_id=eos_id,
                image_token_id=img_id,
                total_rows=total_rows,
                multipliers=mults,
                head_offsets=offsets,
                head_vocab_sizes=vocabs,
            )
        )
        # 64 + 640 = 704 bytes written; pad to 4096
        f.write(b"\x00" * (header_bytes - 704))

        t_start = time.perf_counter()
        conc = min(max(1, workers), 4)

        def encode_chunk(task: tuple[str, int, int]) -> bytes:
            sname, s, e = task
            chunk = idx.read_axis0_slice_f32(sname, s, e, scalar_scale=scalar_scale)
            if row_dtype == DType.Q8_ROW128:
                raw, st = quantize_q8_row(chunk)
                assert st == row_stride
                return raw
            return f32_to_bf16_bytes(chunk)

        chunk_rows = 32768
        with ThreadPoolExecutor(max_workers=conc) as pool:
            for si, sname in enumerate(shard_names):
                total_r = int(idx.meta(sname).shape[0])
                tasks = [
                    (sname, s, min(s + chunk_rows, total_r))
                    for s in range(0, total_r, chunk_rows)
                ]
                for raw in pool.map(encode_chunk, tasks):
                    f.write(raw)
                if n_parts >= 16 and (((si + 1) % 8 == 0) or (si + 1 == n_parts)):
                    print(
                        f"[engram] shard {si + 1}/{n_parts} elapsed={time.perf_counter() - t_start:.1f}s",
                        flush=True,
                    )

    return {
        "file": out_path.name,
        "ple_layer_idx": ple_layer_idx,
        "total_rows": total_rows,
        "row_dim": row_dim,
        "row_dtype": row_dtype.name,
        "row_stride_bytes": row_stride,
        "total_bytes": header_bytes + payload_bytes,
    }


def convert_embed(
    idx: StreamingSafetensorsIndex,
    out_path: Path,
    tc: dict,
    flags: int,
    block_size: tuple[int, int],
) -> dict:
    emb_name = "model.language_model.embed_tokens.weight"
    m = idx.meta(emb_name)
    vocab_size, hidden = int(m.shape[0]), int(m.shape[1])
    row_stride = align_up(4 + hidden, 8)
    header_bytes = DISK_ALIGN
    payload_bytes = vocab_size * row_stride
    scale_key = _find_scale_key(idx, emb_name)

    with open(out_path, "wb") as f:
        f.write(
            pack_common_header(
                FileKind.EMBED,
                header_bytes,
                payload_bytes,
                hidden,
                int(tc["num_hidden_layers"]),
                int(tc["num_experts"]),
                int(tc["moe_intermediate_size"]),
                vocab_size,
                flags,
            )
        )
        f.write(pack_embed_header(vocab_size, hidden, DType.Q8_ROW, row_stride))
        f.write(b"\x00" * (header_bytes - 128))

        for _, _, chunk in idx.iter_axis0_f32(
            emb_name, chunk_rows=4096, scale_name=scale_key, block_size=block_size
        ):
            raw, st = quantize_q8_row(chunk)
            assert st == row_stride
            f.write(raw)

    return {
        "file": out_path.name,
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "row_stride_bytes": row_stride,
        "total_bytes": header_bytes + payload_bytes,
    }


def convert_checkpoint(
    model_dir: Path,
    out_dir: Path,
    engram_dtype_str: str = "q8_row128",
    dense_quant_str: str = "q4_0",
    lm_head_quant_str: str = "q8_0",
    skip_backbone: bool = False,
    skip_experts: bool = False,
    skip_engram: bool = False,
    skip_embed: bool = False,
    workers: int | None = None,
) -> dict:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    if workers is None:
        workers = min(8, os.cpu_count() or 4)

    top_cfg, tc, cfg_raw = _load_merged_text_config(model_dir)
    is_fp8 = False
    flags = FLAG_V_ORDER_HF_GROUPED | FLAG_NORMS_RAW_HF

    dense_quant = DType.Q4_0 if dense_quant_str == "q4_0" else DType.Q8_0
    lm_head_quant = DType.Q8_0 if lm_head_quant_str == "q8_0" else DType.Q4_0
    engram_dtype = DType.Q8_ROW128 if engram_dtype_str == "q8_row128" else DType.BF16

    manifest: dict = {
        "format": "q4elite-v1",
        "source_fp8": False,
        "flags": flags,
        "files": {},
    }

    with StreamingSafetensorsIndex(model_dir) as idx:
        is_fp8, block_size = _is_fp8_model(top_cfg, idx)
        if is_fp8:
            flags |= FLAG_FROM_FP8_SOURCE
        manifest["source_fp8"] = is_fp8
        manifest["flags"] = flags

        if not skip_backbone:
            manifest["files"]["backbone"] = convert_backbone(
                idx, out_dir / "qwen4_backbone.q4e", tc, cfg_raw, flags, block_size, dense_quant, lm_head_quant
            )
        if not skip_experts:
            manifest["files"]["experts"] = convert_experts(
                idx, out_dir / "qwen4_experts.q4e", tc, flags, block_size, workers=workers
            )
        if not skip_engram:
            res = convert_engram(idx, out_dir / "qwen4_engram.q4e", tc, flags, engram_dtype, workers=workers)
            if res is not None:
                manifest["files"]["engram"] = res
        if not skip_embed:
            manifest["files"]["embed"] = convert_embed(
                idx, out_dir / "qwen4_embed.q4e", tc, flags, block_size
            )

    for fname in ("config.json", "generation_config.json", "tokenizer_config.json", "tiktoken.model"):
        src = model_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    manifest["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Convert Qwen4-35B-A3B HF checkpoint to .q4e v1")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--engram-dtype", choices=["q8_row128", "bf16"], default="q8_row128")
    p.add_argument("--dense-quant", choices=["q4_0", "q8_0"], default="q4_0")
    p.add_argument("--lm-head-quant", choices=["q8_0", "q4_0"], default="q8_0")
    p.add_argument("--skip-backbone", action="store_true")
    p.add_argument("--skip-experts", action="store_true")
    p.add_argument("--skip-engram", action="store_true")
    p.add_argument("--skip-embed", action="store_true")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = p.parse_args()

    manifest = convert_checkpoint(
        model_dir=args.model_dir,
        out_dir=args.out_dir,
        engram_dtype_str=args.engram_dtype,
        dense_quant_str=args.dense_quant,
        lm_head_quant_str=args.lm_head_quant,
        skip_backbone=args.skip_backbone,
        skip_experts=args.skip_experts,
        skip_engram=args.skip_engram,
        skip_embed=args.skip_embed,
        workers=args.workers,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
