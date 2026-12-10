"""Convert Q8_0 tensors in qwen4_backbone.q4e into Q6_0 (26 B/block) in qwen4_backbone_q6.q4e.

Reads the existing .q4e backbone without touching tools/q4e_quantizer/ or original files.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path

import numpy as np

MAGIC = b"Q4ELITE1"
FORMAT_VERSION = 1
FILE_KIND_BACKBONE = 1
DISK_ALIGN = 4096

DTYPE_Q8_0 = 3
DTYPE_Q6_0 = 8

COMMON_HEADER_FMT = struct.Struct("<8sIIQQIIIIIIQ")
BACKBONE_HEADER_FMT = struct.Struct("<IIQQ5Q")
TENSOR_ENTRY_FMT = struct.Struct("<96sII4QQQQ")


def align_up(val: int, align: int = DISK_ALIGN) -> int:
    return (val + align - 1) & ~(align - 1)


def quantize_q8_raw_to_q6(raw: bytes, numel: int, chunk_blocks: int = 131072) -> bytes:
    """Convert raw Q8_0 bytes (34 B/block) -> Q6_0 bytes (26 B/block) in chunks."""
    n_blocks = (numel + 31) // 32
    expected_in = n_blocks * 34
    if len(raw) < expected_in:
        raise ValueError(f"Truncated Q8_0 buffer: got {len(raw)}, expected >= {expected_in}")

    out_chunks: list[bytes] = []
    for b0 in range(0, n_blocks, chunk_blocks):
        nb = min(chunk_blocks, n_blocks - b0)
        chunk = np.frombuffer(raw, dtype=np.uint8, count=nb * 34, offset=b0 * 34).reshape(nb, 34)
        scales_q8 = chunk[:, :2].copy().view(np.float16).astype(np.float32)  # [nb, 1]
        qs_q8 = chunk[:, 2:].view(np.int8).astype(np.float32)                # [nb, 32]
        vals = qs_q8 * scales_q8

        amax = np.max(np.abs(vals), axis=1)
        scales_q6 = (amax / np.float32(31.0)).astype(np.float16)
        d_f32 = scales_q6.astype(np.float32)[:, None]
        inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)
        q = np.clip(np.rint(vals * inv_d), -31, 31).astype(np.int16)
        # Ensure exact zero blocks store bias 32 cleanly
        u = np.where(d_f32 > 0.0, q + 32, 32).astype(np.uint8)  # [nb, 32], values in [1..63]

        ql = (u[:, :16] & 0x0F) | ((u[:, 16:] & 0x0F) << 4)
        hi = u >> 4  # [nb, 32] in 0..3
        qh = (
            (hi[:, 0:8] & 3)
            | ((hi[:, 8:16] & 3) << 2)
            | ((hi[:, 16:24] & 3) << 4)
            | ((hi[:, 24:32] & 3) << 6)
        )

        out = np.empty((nb, 26), dtype=np.uint8)
        out[:, :2] = scales_q6.view(np.uint8).reshape(nb, 2)
        out[:, 2:18] = ql
        out[:, 18:26] = qh
        out_chunks.append(out.tobytes())
    return b"".join(out_chunks)


def dequantize_q6(raw: bytes, numel: int) -> np.ndarray:
    n_blocks = (numel + 31) // 32
    buf = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 26).reshape(n_blocks, 26)
    scales = buf[:, :2].copy().view(np.float16).astype(np.float32)
    ql = buf[:, 2:18]
    qh = buf[:, 18:26]
    u = np.empty((n_blocks, 32), dtype=np.int16)
    u[:, 0:8]   = (ql[:, 0:8] & 0x0F)  | ((qh & 0x03) << 4)
    u[:, 8:16]  = (ql[:, 8:16] & 0x0F) | (((qh >> 2) & 0x03) << 4)
    u[:, 16:24] = (ql[:, 0:8] >> 4)    | (((qh >> 4) & 0x03) << 4)
    u[:, 24:32] = (ql[:, 8:16] >> 4)   | (((qh >> 6) & 0x03) << 4)
    return ((u - 32).astype(np.float32) * scales).reshape(-1)[:numel]


def dequantize_q8(raw: bytes, numel: int) -> np.ndarray:
    n_blocks = (numel + 31) // 32
    buf = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 34).reshape(n_blocks, 34)
    scales = buf[:, :2].copy().view(np.float16).astype(np.float32)
    qs = buf[:, 2:].view(np.int8).astype(np.float32)
    return (qs * scales).reshape(-1)[:numel]


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Q8_0 tensors in .q4e backbone to Q6_0.")
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("models/qwen4_35b_a3b_q4e/qwen4_backbone.q4e"),
        help="Input Q8_0 backbone .q4e file",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("models/qwen4_35b_a3b_q4e/qwen4_backbone_q6.q4e"),
        help="Output Q6_0 backbone .q4e file",
    )
    args = parser.parse_args()

    if not args.src.exists():
        print(f"Missing source file: {args.src}", file=sys.stderr)
        sys.exit(1)

    with open(args.src, "rb") as f:
        common_raw = f.read(COMMON_HEADER_FMT.size)
        ch = COMMON_HEADER_FMT.unpack(common_raw)
        magic, ver, fkind, hdr_bytes, payload_bytes, hsz, nl, nexp, moe_is, vsz, flags, res0 = ch
        if magic != MAGIC or ver != FORMAT_VERSION or fkind != FILE_KIND_BACKBONE:
            raise RuntimeError(f"Invalid header in {args.src}")

        bb_raw = f.read(BACKBONE_HEADER_FMT.size)
        n_tensors, cfg_bytes, cfg_off, tbl_off, *bb_res = BACKBONE_HEADER_FMT.unpack(bb_raw)

        f.seek(cfg_off)
        config_bytes = f.read(cfg_bytes)

        f.seek(tbl_off)
        entries = []
        for _ in range(n_tensors):
            eraw = f.read(TENSOR_ENTRY_FMT.size)
            name_b, dt, ndim, s0, s1, s2, s3, d_off, d_bytes, e_res = TENSOR_ENTRY_FMT.unpack(eraw)
            name = name_b.split(b"\x00", 1)[0].decode("utf-8")
            shape = (s0, s1, s2, s3)[:ndim]
            numel = 1
            for s in shape:
                numel *= s
            entries.append(
                {
                    "name": name,
                    "dtype": dt,
                    "ndim": ndim,
                    "shape": (s0, s1, s2, s3),
                    "numel": numel,
                    "src_off": d_off,
                    "src_bytes": d_bytes,
                    "res": e_res,
                }
            )

        print(f"Converting {args.src} -> {args.dst} ({n_tensors} tensors, src header={hdr_bytes}B)")
        new_hdr_end = align_up(tbl_off + n_tensors * TENSOR_ENTRY_FMT.size, DISK_ALIGN)
        if new_hdr_end != hdr_bytes:
            print(f"Note: header_bytes {hdr_bytes} -> {new_hdr_end}")

        tmp_dst = args.dst.with_suffix(".q4e.tmp")
        cur_rel = 0
        q6_converted = 0
        copied_other = 0
        new_entries = []

        with open(tmp_dst, "wb") as out:
            out.write(b"\x00" * new_hdr_end)
            for idx, e in enumerate(entries):
                # data_offset in .q4e is an absolute offset from start of file (after header_bytes)
                f.seek(e["src_off"])
                raw = f.read(e["src_bytes"])
                if e["dtype"] == DTYPE_Q8_0:
                    data = quantize_q8_raw_to_q6(raw, e["numel"])
                    new_dt = DTYPE_Q6_0
                    q6_converted += 1
                    if e["name"] == "lm_head.weight":
                        sample_n = min(1024 * 2048, e["numel"])
                        x8 = dequantize_q8(raw, sample_n)
                        x6 = dequantize_q6(data, sample_n)
                        cos = float(np.dot(x8, x6) / (np.linalg.norm(x8) * np.linalg.norm(x6)))
                        rmse = float(np.sqrt(np.mean((x8 - x6) ** 2)))
                        print(f"  [SelfCheck lm_head sample] cos={cos:.7f} rmse={rmse:.6f}")
                        if not np.isfinite(cos) or cos < 0.999:
                            raise RuntimeError(f"lm_head Q6 self-check failed: cos={cos}")
                else:
                    data = raw
                    new_dt = e["dtype"]
                    copied_other += 1

                cur_rel = align_up(cur_rel, DISK_ALIGN)
                abs_off = new_hdr_end + cur_rel
                out.seek(abs_off)
                out.write(data)
                new_bytes = len(data)
                new_entries.append((e, new_dt, abs_off, new_bytes))
                cur_rel += new_bytes
                if (idx + 1) % 200 == 0 or (idx + 1) == n_tensors:
                    print(f"  processed {idx + 1}/{n_tensors} tensors...", flush=True)

            total_payload = align_up(cur_rel, DISK_ALIGN)
            out.seek(new_hdr_end + cur_rel)
            if total_payload > cur_rel:
                out.write(b"\x00" * (total_payload - cur_rel))

            out.seek(0)
            out.write(
                COMMON_HEADER_FMT.pack(
                    MAGIC, FORMAT_VERSION, FILE_KIND_BACKBONE,
                    new_hdr_end, total_payload, hsz, nl, nexp, moe_is, vsz, flags, res0
                )
            )
            out.write(BACKBONE_HEADER_FMT.pack(n_tensors, cfg_bytes, cfg_off, tbl_off, *bb_res))
            out.seek(cfg_off)
            out.write(config_bytes)
            out.seek(tbl_off)
            for e, new_dt, d_off, d_bytes in new_entries:
                nb = e["name"].encode("utf-8")
                out.write(
                    TENSOR_ENTRY_FMT.pack(
                        nb, new_dt, e["ndim"], *e["shape"], d_off, d_bytes, e["res"]
                    )
                )

        os.replace(tmp_dst, args.dst)
        src_sz = args.src.stat().st_size
        dst_sz = args.dst.stat().st_size
        print(
            f"Done: {q6_converted} Q8_0->Q6_0 converted, {copied_other} preserved. "
            f"Size: {src_sz/1e6:.2f} MB -> {dst_sz/1e6:.2f} MB "
            f"(-{(1.0 - dst_sz/src_sz)*100:.1f}%)"
        )


if __name__ == "__main__":
    main()
