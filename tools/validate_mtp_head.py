#!/usr/bin/env python3
"""Read-only structural check of ``qwen4_mtp.q4e`` against what the engine requires.

Mirrors the tensor names/shapes/dtypes that ``Qwen4Model::load_mtp()`` looks up, plus the
q4e container invariants (header alignment, tensor table bounds, payload alignment).
Run it on the file that will be pushed to the device; it needs no model weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

COMMON = struct.Struct("<8sIIQQIIIIIIQ")
BACKBONE = struct.Struct("<IIQQ5Q")
ENTRY = struct.Struct("<96sII4QQQQ")

MAGIC = b"Q4ELITE1"
H = 2048
HC = 4
HCD = H * HC
N_HEADS = 16
N_KV = 2
HEAD_DIM = 256
IDX_HEADS = 4
IDX_DIM = 128
D_FF = 512
N_EXP = 256
LR = 256
D_SH = 512


def dequant_check(raw: bytes, dtype: int, numel: int, sample=262144) -> float:
    """Recompute a cheap norm ratio so obviously corrupt payloads are caught."""
    import numpy as np

    if dtype == 0:
        arr = np.frombuffer(raw, dtype=np.float32, count=numel).astype(np.float64)
        return float(np.sqrt(np.mean(arr * arr)))
    if dtype == 3:
        nb = (numel + 31) // 32
        buf = np.frombuffer(raw, dtype=np.uint8, count=nb * 34).reshape(nb, 34)
        sc = buf[:, :2].copy().view(np.float16).astype(np.float32)
        q = buf[:, 2:].view(np.int8).astype(np.float32)
        arr = (q * sc).reshape(-1)[:numel]
        return float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    if dtype == 4:
        nb = (numel + 31) // 32
        buf = np.frombuffer(raw, dtype=np.uint8, count=nb * 18).reshape(nb, 18)
        sc = buf[:, :2].copy().view(np.float16).astype(np.float32)
        p = buf[:, 2:]
        q = np.empty((nb, 32), dtype=np.float32)
        q[:, 0::2] = p & 0x0F
        q[:, 1::2] = p >> 4
        arr = ((q - 8.0) * sc).reshape(-1)[:numel]
        return float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    raise ValueError(f"unknown dtype {dtype}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=Path,
                   default=Path("models/qwen4_35b_a3b_q4e/qwen4_mtp.q4e"))
    args = p.parse_args()

    digest = hashlib.sha256()
    with open(args.file, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    size = args.file.stat().st_size

    with open(args.file, "rb") as f:
        magic, version, kind, header_bytes, payload_bytes, hsz, nl, nexp, moe_is, vsz, flags, _ = \
            COMMON.unpack(f.read(COMMON.size))
        n_tensors, cfg_bytes, cfg_off, tbl_off, *rest = BACKBONE.unpack(f.read(BACKBONE.size))
        assert magic == MAGIC and version == 1, "bad magic/version"
        assert kind == 1, f"file_kind {kind} != BACKBONE"
        assert header_bytes % 4096 == 0 and tbl_off + n_tensors * ENTRY.size <= header_bytes
        assert cfg_off >= 128 and cfg_off + cfg_bytes <= header_bytes
        f.seek(tbl_off)
        tensors = {}
        for _ in range(n_tensors):
            nb, dt, ndim, s0, s1, s2, s3, off, nbytes, _res = ENTRY.unpack(f.read(ENTRY.size))
            name = nb.split(b"\x00", 1)[0].decode()
            shape = tuple((s0, s1, s2, s3)[:ndim])
            numel = 1
            for s in shape:
                numel *= s
            expect = {0: numel * 4, 3: ((numel + 31) // 32) * 34, 4: ((numel + 31) // 32) * 18}[dt]
            assert nbytes == expect, f"{name}: {nbytes} bytes != {expect} for dtype {dt}"
            assert off % 4096 == 0 and off + nbytes <= size, f"{name}: bad offset"
            tensors[name] = (dt, shape, off, nbytes)

    required: dict[str, tuple[int, tuple[int, ...]]] = {
        "mtp.eh_proj.weight": (3, (H, 2 * H)),
        "mtp.pre_fc_norm_embedding.weight": (0, (H,)),
        "mtp.pre_fc_norm_hidden.weight": (0, (HCD,)),
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight": (0, (HCD,)),
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": (3, (LR, HCD)),
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight": (3, (HCD, LR)),
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": (0, (HC, HCD)),
        "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": (0, (HCD,)),
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": (3, (LR, HCD)),
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": (3, (HCD, LR)),
        "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight": (0, (HC, HCD)),
        "mtp.layers.0.self_attn.q_proj.weight": (3, (N_HEADS * 2 * HEAD_DIM, H)),
        "mtp.layers.0.self_attn.k_proj.weight": (3, (N_KV * HEAD_DIM, H)),
        "mtp.layers.0.self_attn.v_proj.weight": (3, (N_KV * HEAD_DIM, H)),
        "mtp.layers.0.self_attn.o_proj.weight": (3, (H, N_HEADS * HEAD_DIM)),
        "mtp.layers.0.self_attn.q_norm.weight": (0, (HEAD_DIM,)),
        "mtp.layers.0.self_attn.k_norm.weight": (0, (HEAD_DIM,)),
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": (3, ((IDX_HEADS + 1) * IDX_DIM, H)),
        "mtp.layers.0.self_attn.indexer.q_layernorm.weight": (0, (IDX_DIM,)),
        "mtp.layers.0.self_attn.indexer.k_layernorm.weight": (0, (IDX_DIM,)),
        "mtp.layers.0.mlp.gate.weight": (0, (N_EXP, H)),
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight": (3, (D_SH, H)),
        "mtp.layers.0.mlp.shared_expert.up_proj.weight": (3, (D_SH, H)),
        "mtp.layers.0.mlp.shared_expert.down_proj.weight": (3, (H, D_SH)),
        "mtp.layers.0.mlp.shared_expert_gate.weight": (0, (1, H)),
        "mtp.hyper_connection_mixer.hc_norm.weight": (0, (HCD,)),
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": (3, (LR, HCD)),
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": (3, (HCD, LR)),
    }
    for e in range(N_EXP):
        for part, shape in (("gate_proj", (D_FF, H)), ("up_proj", (D_FF, H)),
                            ("down_proj", (H, D_FF))):
            required[f"mtp.layers.0.mlp.experts.{e}.{part}.weight"] = (4, shape)

    missing = [n for n in required if n not in tensors]
    wrong = [(n, tensors[n][0], tensors[n][1]) for n, (dt, shape) in required.items()
             if n in tensors and (tensors[n][0] != dt or tensors[n][1] != shape)]
    draft_head = tensors.get("mtp.draft_lm_head.weight")
    if draft_head is not None and (draft_head[0] != 4 or draft_head[1] != (248320, H)):
        wrong.append(("mtp.draft_lm_head.weight", draft_head[0], draft_head[1]))
    if missing or wrong:
        print(f"FAIL missing={len(missing)} wrong={len(wrong)}")
        for n in missing[:8]:
            print("  missing", n)
        for w in wrong[:8]:
            print("  wrong", w)
        return 1

    # Payload health: RMS of a few tensors must be finite and non-zero.
    with open(args.file, "rb") as f:
        probes = ["mtp.eh_proj.weight", "mtp.layers.0.self_attn.q_proj.weight",
                  "mtp.layers.0.mlp.experts.0.gate_proj.weight",
                  "mtp.hyper_connection_mixer.input_mix_weight_up.weight"]
        for name in probes:
            dt, shape, off, nbytes = tensors[name]
            numel = 1
            for s in shape:
                numel *= s
            f.seek(off)
            rms = dequant_check(f.read(nbytes), dt, numel)
            print(f"  {name}: dtype={dt} rms={rms:.5f}")
            assert rms > 1e-6, f"{name} looks empty"

    print(f"OK {args.file.name}: {size/1e6:.2f} MB, {len(tensors)} tensors, "
          f"sha256={digest.hexdigest()}")
    print(f"   header={header_bytes} payload={payload_bytes} cfg_bytes={cfg_bytes}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
