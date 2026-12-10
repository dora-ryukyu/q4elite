"""Vectorized NumPy quantization & bit-slicing kernels for .q4e format."""

from __future__ import annotations

import numpy as np

from q4e_schema import align_up


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round float32 to bfloat16 (round-to-nearest-even) and return little-endian bytes."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    return bf16.tobytes()


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shape)


def _pad_to_block32(arr: np.ndarray) -> tuple[np.ndarray, int]:
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    n = flat.size
    rem = n % 32
    if rem != 0:
        flat = np.pad(flat, (0, 32 - rem), mode="constant", constant_values=0.0)
    return flat.reshape(-1, 32), n


def quantize_q8_0(arr: np.ndarray) -> bytes:
    """Blocks of 32: fp16 scale (2B) + int8[32] (32B) = 34 B/block."""
    blocks, _ = _pad_to_block32(arr)
    amax = np.max(np.abs(blocks), axis=1)
    scales = (amax / np.float32(127.0)).astype(np.float16)
    d_f32 = scales.astype(np.float32)[:, None]
    inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)
    qs = np.clip(np.rint(blocks * inv_d), -127, 127).astype(np.int8)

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
    """Blocks of 32: fp16 scale (2B) + 16B linear-pair nibbles (q in [0,15], bias 8) = 18 B/block."""
    blocks, _ = _pad_to_block32(arr)
    amax = np.max(np.abs(blocks), axis=1)
    scales = (amax / np.float32(7.0)).astype(np.float16)
    d_f32 = scales.astype(np.float32)[:, None]
    inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)
    q = np.clip(np.rint(blocks * inv_d) + 8.0, 0, 15).astype(np.uint8)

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
    q[:, 0::2] = (packed & 0x0F).astype(np.float32)
    q[:, 1::2] = (packed >> 4).astype(np.float32)
    return ((q - 8.0) * scales).reshape(-1)[:numel]


def quantize_q4_0_bitsliced(arr: np.ndarray) -> tuple[bytes, bytes, bytes, int]:
    """Decompose Q4_0 bit-exact into (scales_fp16, q_hi_2bit_packed, q_lo_2bit_packed, n_blocks)."""
    blocks, _ = _pad_to_block32(arr)
    n_blocks = blocks.shape[0]
    amax = np.max(np.abs(blocks), axis=1)
    scales = (amax / np.float32(7.0)).astype(np.float16)
    d_f32 = scales.astype(np.float32)[:, None]
    inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)
    q = np.clip(np.rint(blocks * inv_d) + 8.0, 0, 15).astype(np.uint8)

    q_hi = (q >> 2) & 0x03
    q_lo = q & 0x03

    p_hi = (
        q_hi[:, 0::4]
        | (q_hi[:, 1::4] << 2)
        | (q_hi[:, 2::4] << 4)
        | (q_hi[:, 3::4] << 6)
    )
    p_lo = (
        q_lo[:, 0::4]
        | (q_lo[:, 1::4] << 2)
        | (q_lo[:, 2::4] << 4)
        | (q_lo[:, 3::4] << 6)
    )
    return scales.tobytes(), p_hi.tobytes(), p_lo.tobytes(), n_blocks


def dequantize_q4_0_bitsliced(
    scales_bytes: bytes,
    q_hi_bytes: bytes,
    q_lo_bytes: bytes | None,
    numel: int,
) -> np.ndarray:
    """Reconstruct exact Q4_0 (if q_lo_bytes provided) or HOBBIT 2-bit base (if None)."""
    n_blocks = (numel + 31) // 32
    scales = np.frombuffer(scales_bytes, dtype=np.float16, count=n_blocks).astype(np.float32)[:, None]
    p_hi = np.frombuffer(q_hi_bytes, dtype=np.uint8, count=n_blocks * 8).reshape(n_blocks, 8)

    q_hi = np.empty((n_blocks, 32), dtype=np.uint8)
    q_hi[:, 0::4] = p_hi & 0x03
    q_hi[:, 1::4] = (p_hi >> 2) & 0x03
    q_hi[:, 2::4] = (p_hi >> 4) & 0x03
    q_hi[:, 3::4] = (p_hi >> 6) & 0x03

    if q_lo_bytes is None:
        # 2-bit expected centroid within each 4-bin bucket: {0..3}->{1.5}, {4..7}->{5.5}, ...
        vals = (q_hi.astype(np.float32) * 4.0 + 1.5) - 8.0
        return (vals * scales).reshape(-1)[:numel]

    p_lo = np.frombuffer(q_lo_bytes, dtype=np.uint8, count=n_blocks * 8).reshape(n_blocks, 8)
    q_lo = np.empty((n_blocks, 32), dtype=np.uint8)
    q_lo[:, 0::4] = p_lo & 0x03
    q_lo[:, 1::4] = (p_lo >> 2) & 0x03
    q_lo[:, 2::4] = (p_lo >> 4) & 0x03
    q_lo[:, 3::4] = (p_lo >> 6) & 0x03

    q = ((q_hi << 2) | q_lo).astype(np.float32)
    return ((q - 8.0) * scales).reshape(-1)[:numel]


def quantize_q8_row(rows: np.ndarray) -> tuple[bytes, int]:
    """Row-wise int8: float32 scale (4B) + int8[W] + zero pad to 8B multiple."""
    mat = np.ascontiguousarray(rows, dtype=np.float32)
    if mat.ndim != 2:
        raise ValueError(f"quantize_q8_row expects 2D array, got {mat.shape}")
    n_rows, width = mat.shape
    stride = align_up(4 + width, 8)
    amax = np.max(np.abs(mat), axis=1)
    scales = (amax / np.float32(127.0)).astype(np.float32)
    inv_d = np.where(scales > 0.0, 1.0 / scales, 0.0)[:, None]
    qs = np.clip(np.rint(mat * inv_d), -127, 127).astype(np.int8)

    out = np.zeros((n_rows, stride), dtype=np.uint8)
    out[:, :4] = scales.view(np.uint8).reshape(n_rows, 4)
    out[:, 4 : 4 + width] = qs.view(np.uint8)
    return out.tobytes(), stride


def dequantize_q8_row(raw: bytes, n_rows: int, width: int) -> np.ndarray:
    stride = align_up(4 + width, 8)
    buf = np.frombuffer(raw, dtype=np.uint8, count=n_rows * stride).reshape(n_rows, stride)
    scales = buf[:, :4].copy().view(np.float32)
    qs = buf[:, 4 : 4 + width].view(np.int8).astype(np.float32)
    return qs * scales
