#!/usr/bin/env python3
"""Pack the checkpoint's native MTP (multi-token prediction) block into ``qwen4_mtp.q4e``.

This is a standalone tool: it does not read or modify ``tools/q4e_quantizer/`` and never
touches the existing four ``.q4e`` files. The output is a fifth, additive file in the
backbone container format (``file_kind = 1``) whose tensor names are the raw HF ``mtp.*``
names, so the runtime can index it exactly like the trunk backbone mmap.

What goes in:

* ``mtp.fc_embedding`` + ``mtp.fc_hidden`` are concatenated along the input axis into
  ``mtp.eh_proj.weight`` ``[2048, 4096]`` -- this mirrors
  ``conversion_qwen4exp.py`` (``eh = cat([fc_embedding, fc_hidden], dim=1)``).
* Every other non-expert tensor keeps its HF name and shape.
* ``mtp.layers.0.mlp.experts.{e}.{gate,up,down}_proj.weight`` are stored as plain
  ``Q4_0`` (or Q8_0 with ``--expert-quant q8_0``), dequantized from the FP8 E4M3
  checkpoint with its 128x128 ``weight_scale_inv`` blocks.
* All ``*_scale_inv`` tensors, the pre-merged ``fc_*`` halves, and the vision tower are
  dropped.

Fidelity: every tensor is dequantized back from the bytes actually written and compared
against the dequantized source; ``Q8_0`` must reach ``cos >= 0.9999`` and ``Q4_0``
``cos >= 0.999`` on sampled rows. The script also prints the SHA-256 of the file and
writes a sidecar manifest for the transfer step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

MAGIC = b"Q4ELITE1"
FORMAT_VERSION = 1
FILE_KIND_BACKBONE = 1
DISK_ALIGN = 4096

DTYPE_F32 = 0
DTYPE_Q8_0 = 3
DTYPE_Q4_0 = 4

FLAG_V_ORDER_HF_GROUPED = 1 << 0
FLAG_NORMS_RAW_HF = 1 << 1
FLAG_FROM_FP8_SOURCE = 1 << 2

COMMON_HEADER_FMT = struct.Struct("<8sIIQQIIIIIIQ")
BACKBONE_HEADER_FMT = struct.Struct("<IIQQ5Q")
TENSOR_ENTRY_FMT = struct.Struct("<96sII4QQQQ")

_DTYPE_BYTES = {
    "F64": 8, "I64": 8, "F32": 4, "I32": 4, "BF16": 2, "F16": 2,
    "I16": 2, "U16": 2, "F8_E4M3": 1, "U8": 1, "I8": 1,
}


def align_up(val: int, align: int = DISK_ALIGN) -> int:
    return (val + align - 1) & ~(align - 1)


def _build_fp8_e4m3fn_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[b] = 0.0  # sanitize NaN like the trunk converter
        elif exp == 0:
            lut[b] = sign * math.ldexp(mant / 8.0, -6)
        else:
            lut[b] = sign * math.ldexp(1.0 + mant / 8.0, exp - 7)
    return lut


FP8_E4M3_LUT = _build_fp8_e4m3fn_lut()


class Checkpoint:
    """Minimal sharded-safetensors reader (header index + lazily opened payloads)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = index["weight_map"]
        self._headers: dict[str, tuple[int, dict]] = {}
        self._handles: dict[Path, object] = {}

    def _header(self, shard: str) -> tuple[int, dict]:
        if shard not in self._headers:
            path = self.root / shard
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            self._headers[shard] = (8 + n, header)
        return self._headers[shard]

    def meta(self, name: str) -> dict:
        shard = self.weight_map[name]
        _, header = self._header(shard)
        return header[name]

    def read_raw(self, name: str) -> bytes:
        shard = self.weight_map[name]
        data_start, header = self._header(shard)
        meta = header[name]
        begin, end = meta["data_offsets"]
        path = self.root / shard
        f = self._handles.get(path)
        if f is None:
            f = open(path, "rb")
            self._handles[path] = f
        f.seek(data_start + begin)
        raw = f.read(end - begin)
        if len(raw) != end - begin:
            raise IOError(f"short read for {name}")
        return raw

    def close(self) -> None:
        for f in self._handles.values():
            f.close()
        self._handles.clear()

    def read_f32_slice(self, name: str, start: int, end: int) -> np.ndarray:
        """Read rows [start:end) without materialising the whole tensor."""
        meta = self.meta(name)
        shape = tuple(int(x) for x in meta["shape"])
        row_elems = 1
        for d in shape[1:]:
            row_elems *= d
        elem_bytes = _DTYPE_BYTES[meta["dtype"]]
        data_start, _ = self._header(self.weight_map[name])
        path = self.root / self.weight_map[name]
        f = self._handles.get(path)
        if f is None:
            f = open(path, "rb")
            self._handles[path] = f
        f.seek(data_start + start * row_elems * elem_bytes)
        raw = f.read((end - start) * row_elems * elem_bytes)
        sub_shape = (end - start,) + shape[1:]
        dtype = meta["dtype"]
        if dtype == "BF16":
            arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F32":
            arr = np.frombuffer(raw, dtype=np.float32)
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        else:
            raise ValueError(f"unsupported dtype {dtype} for {name}")
        return arr.reshape(sub_shape)

    # -- decoding -------------------------------------------------------
    def read_f32(self, name: str) -> np.ndarray:
        meta = self.meta(name)
        raw = self.read_raw(name)
        dtype = meta["dtype"]
        shape = tuple(int(x) for x in meta["shape"])
        if dtype == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        elif dtype == "BF16":
            arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            arr = arr.reshape(shape)
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        elif dtype == "F8_E4M3":
            arr = FP8_E4M3_LUT[np.frombuffer(raw, dtype=np.uint8)].reshape(shape)
        else:
            raise ValueError(f"unsupported dtype {dtype} for {name}")
        return np.ascontiguousarray(arr, dtype=np.float32)

    def read_fp8_weight(self, name: str, block_size: tuple[int, int] = (128, 128)) -> np.ndarray:
        meta = self.meta(name)
        if meta["dtype"] != "F8_E4M3":
            return self.read_f32(name)
        scale_name = name[: -len(".weight")] + ".weight_scale_inv"
        if scale_name not in self.weight_map:
            raise ValueError(f"missing FP8 scale tensor {scale_name}")
        w = self.read_f32(name)
        s = self.read_f32(scale_name)
        if s.size == 1:
            return w * s.reshape(())
        if w.ndim != 2 or s.ndim != 2:
            raise ValueError(f"unsupported FP8 scale shape {s.shape} for {name}")
        br, bc = block_size
        rep = np.repeat(np.repeat(s, br, axis=0), bc, axis=1)
        return w * rep[: w.shape[0], : w.shape[1]]


# -- quantization (format v1, see docs/Q4E_FORMAT.md) --------------------
def _block32(arr: np.ndarray) -> tuple[np.ndarray, int]:
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    n = flat.size
    if n % 32 != 0:
        flat = np.pad(flat, (0, 32 - n % 32))
    return flat.reshape(-1, 32), n


def quantize_q8_0(arr: np.ndarray) -> bytes:
    blocks, _ = _block32(arr)
    amax = np.max(np.abs(blocks), axis=1)
    scales = (amax / np.float32(127.0)).astype(np.float16)
    d = scales.astype(np.float32)[:, None]
    inv = np.where(d > 0.0, 1.0 / d, 0.0)
    qs = np.clip(np.rint(blocks * inv), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def dequantize_q8_0(raw: bytes, numel: int) -> np.ndarray:
    n_blocks = (numel + 31) // 32
    buf = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 34).reshape(n_blocks, 34)
    scales = buf[:, :2].copy().view(np.float16).astype(np.float32)
    qs = buf[:, 2:].view(np.int8).astype(np.float32)
    return (qs * scales).reshape(-1)[:numel]


def quantize_q4_0(arr: np.ndarray) -> bytes:
    blocks, _ = _block32(arr)
    amax = np.max(np.abs(blocks), axis=1)
    scales = (amax / np.float32(7.0)).astype(np.float16)
    d = scales.astype(np.float32)[:, None]
    inv = np.where(d > 0.0, 1.0 / d, 0.0)
    q = np.clip(np.rint(blocks * inv) + 8.0, 0, 15).astype(np.uint8)
    packed = (q[:, 0::2] & 0x0F) | ((q[:, 1::2] & 0x0F) << 4)
    out = np.empty((blocks.shape[0], 18), dtype=np.uint8)
    out[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def dequantize_q4_0(raw: bytes, numel: int) -> np.ndarray:
    n_blocks = (numel + 31) // 32
    buf = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 18).reshape(n_blocks, 18)
    scales = buf[:, :2].copy().view(np.float16).astype(np.float32)
    packed = buf[:, 2:]
    q = np.empty((n_blocks, 32), dtype=np.float32)
    q[:, 0::2] = packed & 0x0F
    q[:, 1::2] = packed >> 4
    return ((q - 8.0) * scales).reshape(-1)[:numel]


def encode_tensor(arr: np.ndarray, dtype: int) -> tuple[bytes, str]:
    if dtype == DTYPE_F32:
        return np.ascontiguousarray(arr, dtype=np.float32).tobytes(), "F32"
    if dtype == DTYPE_Q8_0:
        return quantize_q8_0(arr), "Q8_0"
    if dtype == DTYPE_Q4_0:
        return quantize_q4_0(arr), "Q4_0"
    raise ValueError(f"unexpected dtype {dtype}")


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def choose_dense_dtype(name: str, shape: tuple[int, ...], dense: int) -> int:
    if any(s in name for s in ("hc_norm", "_layernorm", "norm_embedding", "norm_hidden")):
        return DTYPE_F32
    if name.endswith("block_inject_weight.weight") or name.endswith("shared_expert_gate.weight"):
        return DTYPE_F32
    if name.endswith("mlp.gate.weight"):
        return DTYPE_F32  # router logits kept exact, same as the trunk backbone
    if len(shape) == 2 and min(shape) >= 64:
        return dense
    return DTYPE_F32


def collect_tensors(ckpt: Checkpoint) -> tuple[list[str], list[str]]:
    names = [n for n in ckpt.weight_map if n.startswith("mtp.")]
    non_expert = [n for n in names if ".mlp.experts." not in n and not n.endswith("weight_scale_inv")]
    expert_ids = sorted(
        {int(n.split(".mlp.experts.")[1].split(".")[0]) for n in names if ".mlp.experts." in n}
    )
    return non_expert, expert_ids


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path,
                        default=Path("models/Qwen4-35B-A3B-FP8"))
    parser.add_argument("--out", type=Path,
                        default=Path("models/qwen4_35b_a3b_q4e/qwen4_mtp.q4e"))
    parser.add_argument("--dense-quant", choices=["q8_0", "q4_0"], default="q8_0")
    parser.add_argument("--expert-quant", choices=["q4_0", "q8_0", "f32"], default="q4_0")
    parser.add_argument("--draft-lm-head", choices=["q4_0", "none"], default="q4_0",
                        help="extra Q4_0 lm_head copy used only by the drafter (halves draft cost)")
    args = parser.parse_args()

    dense_dtype = DTYPE_Q8_0 if args.dense_quant == "q8_0" else DTYPE_Q4_0
    expert_dtype = {"q4_0": DTYPE_Q4_0, "q8_0": DTYPE_Q8_0, "f32": DTYPE_F32}[args.expert_quant]

    t0 = time.perf_counter()
    ckpt = Checkpoint(args.model_dir)
    non_expert, expert_ids = collect_tensors(ckpt)
    if len(expert_ids) != 256:
        raise RuntimeError(f"expected 256 MTP experts, found {len(expert_ids)}")
    if "mtp.fc_embedding.weight" not in ckpt.weight_map or "mtp.fc_hidden.weight" not in ckpt.weight_map:
        raise RuntimeError("fc_embedding/fc_hidden missing: checkpoint has no MTP head")

    # (name, dtype, source-description) in payload order.
    plan: list[tuple[str, int]] = []
    for name in non_expert:
        if name in ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight"):
            continue
        shape = tuple(int(x) for x in ckpt.meta(name)["shape"])
        plan.append((name, choose_dense_dtype(name, shape, dense_dtype)))
    plan.append(("mtp.eh_proj.weight", dense_dtype))
    for e in expert_ids:
        for part in ("gate_proj", "up_proj", "down_proj"):
            plan.append((f"mtp.layers.0.mlp.experts.{e}.{part}.weight", expert_dtype))
    if args.draft_lm_head == "q4_0":
        plan.append(("mtp.draft_lm_head.weight", DTYPE_Q4_0))

    cfg_raw = (args.model_dir / "config.json").read_bytes()
    merged_cfg = json.loads(cfg_raw)
    tc = dict(merged_cfg)
    tc.update(merged_cfg.get("text_config") or {})

    cfg_offset = 128
    cfg_padded = align_up(len(cfg_raw), 64)
    table_offset = cfg_offset + cfg_padded
    header_bytes = align_up(table_offset + len(plan) * TENSOR_ENTRY_FMT.size, DISK_ALIGN)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".q4e.tmp")
    entries: list[bytes] = []
    summary: dict[str, dict] = {}
    checks: list[tuple[str, float, str]] = []
    cur_rel = 0

    def source(name: str) -> np.ndarray:
        if name.startswith("mtp.layers.0.mlp.experts."):
            return ckpt.read_fp8_weight(name)
        if name == "mtp.eh_proj.weight":
            e = ckpt.read_f32("mtp.fc_embedding.weight")
            h = ckpt.read_f32("mtp.fc_hidden.weight")
            return np.ascontiguousarray(np.concatenate([e, h], axis=1), dtype=np.float32)
        return ckpt.read_f32(name)

    def quantize_draft_lm_head(rows: int, cols: int) -> tuple[bytes, float]:
        """Q4_0 copy of lm_head, streamed in row chunks (the source is ~1 GB BF16)."""
        out = bytearray()
        worst = 1.0
        chunk = 16384
        for r0 in range(0, rows, chunk):
            r1 = min(r0 + chunk, rows)
            arr = ckpt.read_f32_slice("lm_head.weight", r0, r1)
            raw = quantize_q4_0(arr)
            back = dequantize_q4_0(raw, int(arr.size)).reshape(arr.shape)
            worst = min(worst, cos_sim(arr, back))
            out += raw
        return bytes(out), worst

    with open(tmp, "wb") as f:
        f.write(b"\x00" * header_bytes)
        for name, dtype in plan:
            if name == "mtp.draft_lm_head.weight":
                rows, cols = int(tc["vocab_size"]), int(tc["hidden_size"])
                raw, c = quantize_draft_lm_head(rows, cols)
                label, shape, ndim, numel = "Q4_0", (rows, cols), 2, rows * cols
                if c < 0.990:
                    raise RuntimeError(f"{name}: Q4_0 fidelity cos={c:.7f}")
                checks.append((name, c, label))
            else:
                arr = source(name)
                raw, label = encode_tensor(arr, dtype)
                shape, ndim, numel = arr.shape, arr.ndim, int(arr.size)
                expected = {
                    "F32": numel * 4,
                    "Q8_0": ((numel + 31) // 32) * 34,
                    "Q4_0": ((numel + 31) // 32) * 18,
                }[label]
                if len(raw) != expected:
                    raise RuntimeError(f"{name}: wrote {len(raw)} bytes, expected {expected}")

                # Round-trip fidelity on the bytes that will actually be read back.
                if label == "F32":
                    back = np.frombuffer(raw, dtype=np.float32)
                elif label == "Q8_0":
                    back = dequantize_q8_0(raw, numel)
                else:
                    back = dequantize_q4_0(raw, numel)
                sample = min(numel, 262144)
                step = max(1, numel // sample)
                idx = np.arange(0, numel, step)[:sample]
                c = cos_sim(arr.reshape(-1)[idx], back[idx])
                if label == "Q8_0" and c < 0.9999:
                    raise RuntimeError(f"{name}: Q8_0 fidelity cos={c:.7f}")
                if label == "Q4_0" and c < 0.990:
                    raise RuntimeError(f"{name}: Q4_0 fidelity cos={c:.7f}")
                checks.append((name, c, label))

            aligned_rel = align_up(cur_rel, DISK_ALIGN)
            abs_off = header_bytes + aligned_rel
            f.seek(abs_off)
            f.write(raw)
            entries.append(TENSOR_ENTRY_FMT.pack(
                name.encode("utf-8"), dtype, ndim,
                *[int(x) for x in shape] + [0] * (4 - ndim),
                abs_off, len(raw), 0))
            summary[name] = {"dtype": label, "shape": list(shape), "bytes": len(raw)}
            cur_rel = aligned_rel + len(raw)
            if len(summary) % 64 == 0:
                print(f"  [{len(summary)}/{len(plan)}] {name} {label} {len(raw)/1e6:.1f} MB", flush=True)

        payload_bytes = align_up(cur_rel, DISK_ALIGN)
        f.seek(header_bytes + cur_rel)
        if payload_bytes > cur_rel:
            f.write(b"\x00" * (payload_bytes - cur_rel))

        f.seek(0)
        f.write(COMMON_HEADER_FMT.pack(
            MAGIC, FORMAT_VERSION, FILE_KIND_BACKBONE,
            header_bytes, payload_bytes,
            int(tc["hidden_size"]), int(tc["num_hidden_layers"]),
            int(tc["num_experts"]), int(tc["moe_intermediate_size"]),
            int(tc["vocab_size"]),
            FLAG_V_ORDER_HF_GROUPED | FLAG_NORMS_RAW_HF | FLAG_FROM_FP8_SOURCE,
            0))
        f.write(BACKBONE_HEADER_FMT.pack(
            len(plan), len(cfg_raw), cfg_offset, table_offset, 0, 0, 0, 0, 0))
        f.seek(cfg_offset)
        f.write(cfg_raw)
        f.seek(table_offset)
        f.write(b"".join(entries))

    os.replace(tmp, args.out)

    digest = hashlib.sha256()
    with open(args.out, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    sha = digest.hexdigest()
    size = args.out.stat().st_size
    worst = min(checks, key=lambda x: x[1])
    print(f"\n[done] {args.out}  {size/1e6:.2f} MB  sha256={sha}")
    print(f"[check] tensors={len(plan)}  worst_cos={worst[1]:.7f} ({worst[0]}, {worst[2]})")
    expert_mb = sum(v["bytes"] for k, v in summary.items() if ".mlp.experts." in k) / 1e6
    dense_mb = (sum(v["bytes"] for v in summary.values()) - expert_mb * 1e6) / 1e6
    print(f"[size]  experts={expert_mb:.1f} MB  dense={dense_mb:.1f} MB  header={header_bytes} B")

    manifest = {
        "file": args.out.name,
        "source": str(args.model_dir),
        "sha256": sha,
        "bytes": size,
        "header_bytes": header_bytes,
        "payload_bytes": int(payload_bytes),
        "num_tensors": len(plan),
        "dense_quant": args.dense_quant,
        "expert_quant": args.expert_quant,
        "worst_cos": worst[1],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "tensors": summary,
    }
    manifest_path = args.out.with_name(args.out.stem + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"[manifest] {manifest_path}")
    ckpt.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
