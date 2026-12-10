"""Binary schema definitions matching engine/common/q4e_format.h byte-for-byte."""

from __future__ import annotations

import struct
from enum import IntEnum

MAGIC = b"Q4ELITE1"
FORMAT_VERSION = 1
DISK_ALIGN = 4096


class FileKind(IntEnum):
    BACKBONE = 1
    EXPERTS = 2
    ENGRAM = 3
    EMBED = 4


class DType(IntEnum):
    F32 = 0
    F16 = 1
    BF16 = 2
    Q8_0 = 3
    Q4_0 = 4
    Q4_0_BITSLICED = 5
    Q8_ROW128 = 6
    Q8_ROW = 7


FLAG_V_ORDER_HF_GROUPED = 1 << 0
FLAG_NORMS_RAW_HF = 1 << 1
FLAG_FROM_FP8_SOURCE = 1 << 2

COMMON_HEADER_FMT = struct.Struct("<8sIIQQIIIIIIQ")
assert COMMON_HEADER_FMT.size == 64

BACKBONE_HEADER_FMT = struct.Struct("<IIQQ5Q")
assert BACKBONE_HEADER_FMT.size == 64

TENSOR_ENTRY_FMT = struct.Struct("<96sII4QQQQ")
assert TENSOR_ENTRY_FMT.size == 160

EXPERTS_HEADER_FMT = struct.Struct("<7I9I")
assert EXPERTS_HEADER_FMT.size == 64

ENGRAM_HEADER_FMT = struct.Struct("<10IQ8Q32Q32Q2Q")
assert ENGRAM_HEADER_FMT.size == 640

EMBED_HEADER_FMT = struct.Struct("<4I6Q")
assert EMBED_HEADER_FMT.size == 64


def align_up(val: int, align: int = DISK_ALIGN) -> int:
    return (val + align - 1) & ~(align - 1)


def pack_common_header(
    file_kind: FileKind,
    header_bytes: int,
    payload_bytes: int,
    hidden_size: int,
    num_hidden_layers: int,
    num_experts: int,
    moe_intermediate_size: int,
    vocab_size: int,
    flags: int,
) -> bytes:
    return COMMON_HEADER_FMT.pack(
        MAGIC,
        FORMAT_VERSION,
        int(file_kind),
        header_bytes,
        payload_bytes,
        hidden_size,
        num_hidden_layers,
        num_experts,
        moe_intermediate_size,
        vocab_size,
        flags,
        0,
    )


def unpack_common_header(buf: bytes) -> dict:
    vals = COMMON_HEADER_FMT.unpack(buf[: COMMON_HEADER_FMT.size])
    return {
        "magic": vals[0],
        "version": vals[1],
        "file_kind": FileKind(vals[2]),
        "header_bytes": vals[3],
        "payload_bytes": vals[4],
        "hidden_size": vals[5],
        "num_hidden_layers": vals[6],
        "num_experts": vals[7],
        "moe_intermediate_size": vals[8],
        "vocab_size": vals[9],
        "flags": vals[10],
    }


def pack_backbone_header(
    num_tensors: int,
    config_json_bytes: int,
    config_json_offset: int,
    table_offset: int,
) -> bytes:
    return BACKBONE_HEADER_FMT.pack(
        num_tensors, config_json_bytes, config_json_offset, table_offset, 0, 0, 0, 0, 0
    )


def pack_tensor_entry(
    name: str,
    dtype: DType,
    shape: tuple[int, ...],
    data_offset: int,
    data_bytes: int,
) -> bytes:
    name_b = name.encode("utf-8")
    if len(name_b) >= 96:
        raise ValueError(f"Tensor name exceeds 95 bytes ({len(name_b)}): {name}")
    ndim = len(shape)
    if ndim > 4:
        raise ValueError(f"Tensor ndim > 4 not supported: {name} shape={shape}")
    s = list(shape) + [0] * (4 - ndim)
    return TENSOR_ENTRY_FMT.pack(
        name_b, int(dtype), ndim, s[0], s[1], s[2], s[3], data_offset, data_bytes, 0
    )


def pack_experts_header(
    expert_stride_bytes: int,
    slice0_bytes: int,
    slice1_bytes: int,
    blocks_per_expert: int,
    gate_blocks: int,
    up_blocks: int,
    down_blocks: int,
) -> bytes:
    return EXPERTS_HEADER_FMT.pack(
        expert_stride_bytes,
        slice0_bytes,
        slice1_bytes,
        blocks_per_expert,
        gate_blocks,
        up_blocks,
        down_blocks,
        0, 0, 0, 0, 0, 0, 0, 0, 0,
    )


def pack_engram_header(
    ple_layer_idx: int,
    ngram_size: int,
    heads_per_ngram: int,
    num_heads: int,
    row_dim: int,
    row_dtype: DType,
    row_stride_bytes: int,
    eos_token_id: int,
    image_token_id: int,
    total_rows: int,
    multipliers: list[int],
    head_offsets: list[int],
    head_vocab_sizes: list[int],
) -> bytes:
    if len(multipliers) > 8:
        raise ValueError(f"multipliers len > 8: {len(multipliers)}")
    if len(head_offsets) > 32 or len(head_vocab_sizes) > 32:
        raise ValueError("head_offsets / head_vocab_sizes len > 32")
    m8 = [int(x) & 0xFFFFFFFFFFFFFFFF for x in multipliers] + [0] * (8 - len(multipliers))
    ho32 = [int(x) for x in head_offsets] + [0] * (32 - len(head_offsets))
    hv32 = [int(x) for x in head_vocab_sizes] + [0] * (32 - len(head_vocab_sizes))
    return ENGRAM_HEADER_FMT.pack(
        ple_layer_idx,
        ngram_size,
        heads_per_ngram,
        num_heads,
        row_dim,
        int(row_dtype),
        row_stride_bytes,
        eos_token_id,
        image_token_id,
        0,
        total_rows,
        *m8,
        *ho32,
        *hv32,
        0,
        0,
    )


def pack_embed_header(
    vocab_size: int, hidden_size: int, row_dtype: DType, row_stride_bytes: int
) -> bytes:
    return EMBED_HEADER_FMT.pack(
        vocab_size, hidden_size, int(row_dtype), row_stride_bytes, 0, 0, 0, 0, 0, 0
    )
