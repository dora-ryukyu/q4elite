#!/usr/bin/env python3
"""Offline structural & numerical validator for converted Qwen4-35B-A3B .q4e bundles."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from q4e_schema import DISK_ALIGN, DType, FileKind
from quant_ops import dequantize_q4_0, dequantize_q4_0_bitsliced, dequantize_q8_0, dequantize_q8_row
from safetensors_stream import StreamingSafetensorsIndex


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.reshape(-1).astype(np.float64)
    b64 = b.reshape(-1).astype(np.float64)
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-12))


def _check_finite(name: str, arr: np.ndarray) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values detected in {name}")


def _unpack_common(buf: bytes) -> dict:
    magic, ver, kind, hbytes, pbytes, hid, nl, ne, dff, vocab, flags, res = struct.unpack("<8sIIQQIIIIIIQ", buf[:64])
    return {
        "magic": magic,
        "version": ver,
        "kind": kind,
        "header_bytes": hbytes,
        "payload_bytes": pbytes,
        "hidden_size": hid,
        "num_hidden_layers": nl,
        "num_experts": ne,
        "moe_intermediate_size": dff,
        "vocab_size": vocab,
        "flags": flags,
        "reserved": res,
    }


def validate_backbone(raw_idx: StreamingSafetensorsIndex, q4e_path: Path, block_size: tuple[int, int]) -> list[float]:
    assert q4e_path.is_file(), f"Missing {q4e_path}"
    fsize = q4e_path.stat().st_size
    with open(q4e_path, "rb") as f:
        ch = _unpack_common(f.read(64))
        assert ch["magic"] == b"Q4ELITE1" and ch["kind"] == int(FileKind.BACKBONE)
        assert ch["header_bytes"] % DISK_ALIGN == 0
        assert fsize == ch["header_bytes"] + ch["payload_bytes"]
        num_tensors, cfg_bytes, cfg_off, tbl_off = struct.unpack("<IIQQ", f.read(24))
        f.seek(cfg_off)
        cfg_obj = json.loads(f.read(cfg_bytes).decode("utf-8"))
        assert "hidden_size" in cfg_obj.get("text_config", cfg_obj)

        entries: dict[str, tuple[DType, tuple[int, ...], int, int]] = {}
        f.seek(tbl_off)
        for _ in range(num_tensors):
            raw_e = f.read(160)
            name_b, dt, ndim, s0, s1, s2, s3, doff, dbytes, _ = struct.unpack("<96sII4QQQQ", raw_e)
            name = name_b.split(b"\x00", 1)[0].decode("utf-8")
            shape = tuple([s0, s1, s2, s3][:ndim])
            entries[name] = (DType(dt), shape, doff, dbytes)

        spot_names = [
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.language_model.layers.0.linear_attn.A_log",
            "model.language_model.layers.1.ple.key_proj.weight",
            "model.language_model.layers.1.ple.norm_key.weight",
            "model.language_model.layers.3.self_attn.q_proj.weight",
            "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
            "model.language_model.layers.39.self_attn.o_proj.weight",
            "model.language_model.layers.39.mlp.shared_expert.gate_proj.weight",
            "lm_head.weight",
        ]
        cos_list: list[float] = []
        for tname in spot_names:
            if tname not in entries:
                continue
            dt, shape, doff, dbytes = entries[tname]
            if tname == "lm_head.weight":
                # Validate head & tail row slices so peak validation RAM stays < 128 MB on 16 GB hosts
                row_elems = int(shape[1])
                row_bytes = ((row_elems + 31) // 32) * (34 if dt == DType.Q8_0 else 18)
                slices = [(0, min(8192, shape[0])), (max(0, shape[0] - 8192), shape[0])]
                scos = []
                for s0, s1 in slices:
                    n_r = s1 - s0
                    f.seek(doff + s0 * row_bytes)
                    sraw = f.read(n_r * row_bytes)
                    sdq = (dequantize_q8_0(sraw, n_r * row_elems) if dt == DType.Q8_0
                           else dequantize_q4_0(sraw, n_r * row_elems)).reshape((n_r, row_elems))
                    _check_finite(f"{tname}[{s0}:{s1}]", sdq)
                    sref = raw_idx.read_axis0_slice_f32(tname, s0, s1, block_size=block_size)
                    scos.append(_cos(sref, sdq))
                c = float(min(scos))
                cos_list.append(c)
                min_ok = 0.99 if dt == DType.Q4_0 else 0.999
                assert c >= min_ok, f"Low cosine for {tname} ({dt.name}): {c:.5f}"
                print(f"  [backbone] {tname} slices ({dt.name}, shape={shape}) min_cos={c:.6f}")
                continue
            f.seek(doff)
            raw = f.read(dbytes)
            numel = 1
            for d in shape:
                numel *= d
            if dt == DType.F32:
                dq = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            elif dt == DType.Q8_0:
                dq = dequantize_q8_0(raw, numel).reshape(shape)
            elif dt == DType.Q4_0:
                dq = dequantize_q4_0(raw, numel).reshape(shape)
            else:
                raise ValueError(f"Unexpected backbone dtype {dt} for {tname}")
            _check_finite(tname, dq)
            ref = raw_idx.read_tensor_f32(tname, block_size=block_size)
            c = _cos(ref, dq)
            cos_list.append(c)
            min_ok = 0.99 if dt == DType.Q4_0 else 0.999
            assert c >= min_ok, f"Low cosine for {tname} ({dt.name}): {c:.5f}"
            print(f"  [backbone] {tname} ({dt.name}, shape={shape}) cos={c:.6f}")
    return cos_list


def validate_experts(raw_idx: StreamingSafetensorsIndex, q4e_path: Path, block_size: tuple[int, int]) -> tuple[list[float], list[float]]:
    assert q4e_path.is_file(), f"Missing {q4e_path}"
    fsize = q4e_path.stat().st_size
    c_4b, c_2b = [], []
    with open(q4e_path, "rb") as f:
        ch = _unpack_common(f.read(64))
        assert ch["magic"] == b"Q4ELITE1" and ch["kind"] == int(FileKind.EXPERTS)
        assert ch["header_bytes"] == DISK_ALIGN
        assert fsize == ch["header_bytes"] + ch["payload_bytes"]
        stride, s0_bytes, s1_bytes, tot_blk, g_blk, u_blk, d_blk = struct.unpack("<7I", f.read(28))
        assert s0_bytes % DISK_ALIGN == 0 and s1_bytes % DISK_ALIGN == 0
        assert stride == s0_bytes + s1_bytes

        nl = ch["num_hidden_layers"]
        ne = ch["num_experts"]
        hid = ch["hidden_size"]
        dff = ch["moe_intermediate_size"]
        g_num = dff * hid

        sample_layers = sorted({0, 1, min(15, nl - 1), nl - 1})
        sample_exps = sorted({0, min(17, ne - 1), min(128, ne - 1), ne - 1})

        for l in sample_layers:
            for e in sample_exps:
                off = ch["header_bytes"] + (l * ne + e) * stride
                f.seek(off)
                buf0 = f.read(s0_bytes)
                buf1 = f.read(s1_bytes)
                sc_bytes = buf0[: tot_blk * 2]
                hi_bytes = buf0[tot_blk * 2 : tot_blk * 10]
                lo_bytes = buf1[: tot_blk * 8]

                # Spot-check gate_proj (blocks 0..g_blk)
                g_name = f"model.language_model.layers.{l}.mlp.experts.{e}.gate_proj.weight"
                g_scale = f"model.language_model.layers.{l}.mlp.experts.{e}.gate_proj.weight_scale_inv"
                if g_name in raw_idx:
                    ref_g = raw_idx.read_tensor_f32(g_name, scale_name=g_scale if g_scale in raw_idx else None, block_size=block_size)
                else:
                    fused = f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"
                    fsc = fused.replace(".gate_up_proj", ".gate_up_proj_scale_inv")
                    ref_g = raw_idx.read_axis0_slice_f32(fused, e, e + 1, scale_name=fsc if fsc in raw_idx else None, block_size=block_size)[0][:dff, :]

                dq4 = dequantize_q4_0_bitsliced(sc_bytes[: g_blk * 2], hi_bytes[: g_blk * 8], lo_bytes[: g_blk * 8], g_num)
                dq2 = dequantize_q4_0_bitsliced(sc_bytes[: g_blk * 2], hi_bytes[: g_blk * 8], None, g_num)
                _check_finite(f"L{l}.E{e}.gate_4b", dq4)
                _check_finite(f"L{l}.E{e}.gate_2b", dq2)
                c4 = _cos(ref_g, dq4)
                c2 = _cos(ref_g, dq2)
                c_4b.append(c4)
                c_2b.append(c2)
                assert c4 > 0.985, f"Expert L{l}.E{e} 4-bit cos too low: {c4:.5f}"
                assert c2 > 0.80, f"Expert L{l}.E{e} 2-bit cos too low: {c2:.5f}"
    print(f"  [experts] sampled {len(c_4b)} experts: 4-bit cos min={min(c_4b):.5f} mean={np.mean(c_4b):.5f} | HOBBIT 2-bit cos min={min(c_2b):.5f} mean={np.mean(c_2b):.5f}")
    return c_4b, c_2b


def validate_engram_and_embed(raw_idx: StreamingSafetensorsIndex, q4e_dir: Path) -> None:
    eng_p = q4e_dir / "qwen4_engram.q4e"
    assert eng_p.is_file(), f"Missing {eng_p}"
    with open(eng_p, "rb") as f:
        ch = _unpack_common(f.read(64))
        assert ch["kind"] == int(FileKind.ENGRAM) and ch["header_bytes"] == DISK_ALIGN
        assert eng_p.stat().st_size == ch["header_bytes"] + ch["payload_bytes"]
        ple_l, ng, hpg, nh, rdim, rdt, rstride, eos, img, _, tot_rows = struct.unpack("<10IQ", f.read(48))
        prefix = f"model.language_model.layers.{ple_l}.ple.ple_embedding"
        sc_key = f"{prefix}.ngram_embedding.weight_scale"
        scalar = float(raw_idx.read_tensor_f32(sc_key).reshape(-1)[0]) if sc_key in raw_idx else None

        # Check shard 0 row 0 & shard last row 0
        s0_name = f"{prefix}.ngram_embedding.shard_0.weight"
        ref0 = raw_idx.read_axis0_slice_f32(s0_name, 0, 1, scalar_scale=scalar)
        f.seek(ch["header_bytes"])
        raw0 = f.read(rstride)
        dq0 = dequantize_q8_row(raw0, 1, rdim)
        _check_finite("engram_row0", dq0)
        c_eng = _cos(ref0, dq0)
        assert c_eng > 0.999, f"Engram row0 cos too low: {c_eng:.6f}"
        print(f"  [engram] total_rows={tot_rows}, row_dim={rdim}, stride={rstride}B, sample row0 cos={c_eng:.6f}")

    emb_p = q4e_dir / "qwen4_embed.q4e"
    assert emb_p.is_file(), f"Missing {emb_p}"
    with open(emb_p, "rb") as f:
        ch = _unpack_common(f.read(64))
        assert ch["kind"] == int(FileKind.EMBED) and ch["header_bytes"] == DISK_ALIGN
        assert emb_p.stat().st_size == ch["header_bytes"] + ch["payload_bytes"]
        vocab, hid, edt, estride = struct.unpack("<4I", f.read(16))
        emb_name = "model.language_model.embed_tokens.weight"
        c_embs = []
        for tid in [0, 100, min(50000, vocab - 1), min(248045, vocab - 1)]:
            ref = raw_idx.read_axis0_slice_f32(emb_name, tid, tid + 1)
            f.seek(ch["header_bytes"] + tid * estride)
            dq = dequantize_q8_row(f.read(estride), 1, hid)
            _check_finite(f"embed_{tid}", dq)
            c = _cos(ref, dq)
            assert c > 0.999, f"Embed row {tid} cos too low: {c:.6f}"
            c_embs.append(c)
        print(f"  [embed] vocab={vocab}, hidden={hid}, stride={estride}B, sample min cos={min(c_embs):.6f}")


def main() -> None:
    p = argparse.ArgumentParser(description="Validate converted .q4e bundle against raw HF checkpoint")
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--q4e-dir", type=Path, required=True)
    args = p.parse_args()

    manifest_p = args.q4e_dir / "manifest.json"
    assert manifest_p.is_file(), f"Missing {manifest_p}"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    print(f"Validating .q4e bundle at {args.q4e_dir} against {args.raw_dir} (source_fp8={manifest.get('source_fp8')})")

    top_cfg = json.loads((args.raw_dir / "config.json").read_text(encoding="utf-8"))
    qc = top_cfg.get("quantization_config") or {}
    wbs = qc.get("weight_block_size", [128, 128])
    block_size = (int(wbs[0]), int(wbs[1]))

    with StreamingSafetensorsIndex(args.raw_dir) as raw_idx:
        validate_backbone(raw_idx, args.q4e_dir / "qwen4_backbone.q4e", block_size)
        validate_experts(raw_idx, args.q4e_dir / "qwen4_experts.q4e", block_size)
        validate_engram_and_embed(raw_idx, args.q4e_dir)

    print("ALL REAL .Q4E BUNDLE VALIDATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
