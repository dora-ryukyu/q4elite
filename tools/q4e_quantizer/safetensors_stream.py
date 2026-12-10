"""Pure Python + NumPy streaming SafeTensors reader (BF16, F16, F32, I64, OCP FP8 E4M3)."""

from __future__ import annotations

import json
import math
import struct
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator

import numpy as np


def _build_fp8_e4m3fn_lut() -> np.ndarray:
    """Build exact 256-entry lookup table for float8_e4m3fn (OCP FP8 E4M3)."""
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[b] = 0.0  # NaN sanitized to 0.0 for quantization safety
        elif exp == 0:
            lut[b] = sign * math.ldexp(mant / 8.0, -6)
        else:
            lut[b] = sign * math.ldexp(1.0 + mant / 8.0, exp - 7)
    return lut


FP8_E4M3_LUT = _build_fp8_e4m3fn_lut()

_DTYPE_BYTES = {
    "F64": 8,
    "I64": 8,
    "F32": 4,
    "I32": 4,
    "BF16": 2,
    "F16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "U8": 1,
    "I8": 1,
}


@dataclass(frozen=True)
class TensorMeta:
    name: str
    file_path: Path
    dtype: str
    shape: tuple[int, ...]
    data_start: int
    rel_begin: int
    rel_end: int

    @property
    def num_bytes(self) -> int:
        return self.rel_end - self.rel_begin

    @property
    def abs_offset(self) -> int:
        return self.data_start + self.rel_begin


def _decode_raw_to_f32(raw_bytes: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    if dtype == "F32":
        return np.frombuffer(raw_bytes, dtype=np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32).reshape(shape)
    if dtype == "BF16":
        u16 = np.frombuffer(raw_bytes, dtype=np.uint16)
        return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
    if dtype == "F8_E4M3":
        u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
        return FP8_E4M3_LUT[u8].reshape(shape)
    if dtype in ("I64", "I32"):
        np_dt = np.int64 if dtype == "I64" else np.int32
        return np.frombuffer(raw_bytes, dtype=np_dt).astype(np.float32).reshape(shape)
    raise ValueError(f"Unsupported safetensors dtype for float32 conversion: {dtype}")


class StreamingSafetensorsIndex:
    """Indexes all tensors across single or sharded .safetensors files without mapping payload data."""

    def __init__(self, model_dir: Path, max_handles_per_thread: int = 16) -> None:
        self.model_dir = Path(model_dir)
        self.max_handles_per_thread = max(4, max_handles_per_thread)
        self.tensors: dict[str, TensorMeta] = {}
        self._tls = threading.local()
        self._mu = threading.Lock()
        self._all_handles: list[BinaryIO] = []
        self._load_index()

    def __enter__(self) -> "StreamingSafetensorsIndex":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        with self._mu:
            for f in self._all_handles:
                try:
                    f.close()
                except OSError:
                    pass
            self._all_handles.clear()
        cache = getattr(self._tls, "handles", None)
        if cache is not None:
            cache.clear()

    def _get_handle(self, path: Path) -> BinaryIO:
        cache: OrderedDict[Path, BinaryIO] | None = getattr(self._tls, "handles", None)
        if cache is None:
            cache = OrderedDict()
            self._tls.handles = cache
        f = cache.get(path)
        if f is not None:
            cache.move_to_end(path)
            return f
        if len(cache) >= self.max_handles_per_thread:
            _, old_f = cache.popitem(last=False)
            with self._mu:
                if old_f in self._all_handles:
                    self._all_handles.remove(old_f)
            try:
                old_f.close()
            except OSError:
                pass
        f = open(path, "rb")
        cache[path] = f
        with self._mu:
            self._all_handles.append(f)
        return f

    def _index_single_file(self, sf_path: Path) -> None:
        with open(sf_path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr_json = json.loads(f.read(hdr_len).decode("utf-8"))
            data_start = 8 + hdr_len
        for name, info in hdr_json.items():
            if name == "__metadata__":
                continue
            self.tensors[name] = TensorMeta(
                name=name,
                file_path=sf_path,
                dtype=info["dtype"],
                shape=tuple(int(x) for x in info["shape"]),
                data_start=data_start,
                rel_begin=int(info["data_offsets"][0]),
                rel_end=int(info["data_offsets"][1]),
            )

    def _load_index(self) -> None:
        idx_path = self.model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            with open(idx_path, "r", encoding="utf-8") as f:
                weight_map = json.load(f)["weight_map"]
            shard_files = sorted(set(weight_map.values()))
            for sf in shard_files:
                self._index_single_file(self.model_dir / sf)
            return
        single = self.model_dir / "model.safetensors"
        if single.is_file():
            self._index_single_file(single)
            return
        sf_list = sorted(self.model_dir.glob("*.safetensors"))
        if not sf_list:
            raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")
        for sf in sf_list:
            self._index_single_file(sf)

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def meta(self, name: str) -> TensorMeta:
        return self.tensors[name]

    def read_int64(self, name: str) -> np.ndarray:
        m = self.tensors[name]
        f = self._get_handle(m.file_path)
        f.seek(m.abs_offset)
        raw = f.read(m.num_bytes)
        if m.dtype == "I64":
            return np.frombuffer(raw, dtype=np.int64).reshape(m.shape).copy()
        if m.dtype == "I32":
            return np.frombuffer(raw, dtype=np.int32).astype(np.int64).reshape(m.shape)
        raise ValueError(f"Expected integer tensor for {name}, got {m.dtype}")

    def read_tensor_f32(
        self,
        name: str,
        scale_name: str | None = None,
        block_size: tuple[int, int] = (128, 128),
        scalar_scale: float | None = None,
    ) -> np.ndarray:
        m = self.tensors[name]
        f = self._get_handle(m.file_path)
        f.seek(m.abs_offset)
        raw = f.read(m.num_bytes)
        arr = _decode_raw_to_f32(raw, m.dtype, m.shape)
        if m.dtype == "F8_E4M3":
            if scale_name and scale_name in self.tensors:
                arr = self._apply_scale_inv(arr, self.read_tensor_f32(scale_name), block_size)
            elif scalar_scale is not None:
                arr = arr * np.float32(scalar_scale)
        return arr

    def read_axis0_slice_f32(
        self,
        name: str,
        start: int,
        end: int,
        scale_name: str | None = None,
        block_size: tuple[int, int] = (128, 128),
        scalar_scale: float | None = None,
    ) -> np.ndarray:
        """Read axis-0 slice [start:end, ...] from disk without loading full tensor."""
        m = self.tensors[name]
        if start < 0 or end > m.shape[0] or start >= end:
            raise IndexError(f"Invalid slice [{start}:{end}] for {name} shape={m.shape}")
        row_elems = 1
        for d in m.shape[1:]:
            row_elems *= d
        elem_bytes = _DTYPE_BYTES[m.dtype]
        byte_off = m.abs_offset + start * row_elems * elem_bytes
        byte_len = (end - start) * row_elems * elem_bytes
        f = self._get_handle(m.file_path)
        f.seek(byte_off)
        raw = f.read(byte_len)
        sub_shape = (end - start,) + m.shape[1:]
        arr = _decode_raw_to_f32(raw, m.dtype, sub_shape)
        if m.dtype == "F8_E4M3":
            if scale_name and scale_name in self.tensors:
                br, bc = block_size
                sm = self.tensors[scale_name]
                if len(sm.shape) == 2 and len(sub_shape) == 2:
                    s0 = start // br
                    s1 = (end - 1) // br + 1
                    scale_slice = self.read_axis0_slice_f32(scale_name, s0, s1)
                    # Broadcast scale_slice rows aligned to chunk start
                    rep_r = np.repeat(scale_slice, br, axis=0)
                    row_off = start - s0 * br
                    rep_r = rep_r[row_off : row_off + (end - start)]
                    rep_rc = np.repeat(rep_r, bc, axis=1)[:, : sub_shape[1]]
                    arr = arr * rep_rc
                else:
                    scale_full = self.read_tensor_f32(scale_name)
                    arr = self._apply_scale_inv(arr, scale_full, block_size, axis0_offset=start)
            elif scalar_scale is not None:
                arr = arr * np.float32(scalar_scale)
        return arr

    def iter_axis0_f32(
        self,
        name: str,
        chunk_rows: int = 4096,
        scale_name: str | None = None,
        block_size: tuple[int, int] = (128, 128),
        scalar_scale: float | None = None,
    ) -> Iterator[tuple[int, int, np.ndarray]]:
        total_rows = self.tensors[name].shape[0]
        for s in range(0, total_rows, chunk_rows):
            e = min(s + chunk_rows, total_rows)
            yield s, e, self.read_axis0_slice_f32(
                name, s, e, scale_name=scale_name, block_size=block_size, scalar_scale=scalar_scale
            )

    @staticmethod
    def _apply_scale_inv(
        arr: np.ndarray,
        scale_inv: np.ndarray,
        block_size: tuple[int, int],
        axis0_offset: int = 0,
    ) -> np.ndarray:
        if scale_inv.size == 1:
            return arr * scale_inv.reshape(())
        if arr.ndim == 2 and scale_inv.ndim == 2:
            br, bc = block_size
            rep = np.repeat(np.repeat(scale_inv, br, axis=0), bc, axis=1)
            return arr * rep[axis0_offset : axis0_offset + arr.shape[0], : arr.shape[1]]
        raise ValueError(
            f"Unsupported FP8 scale shape {scale_inv.shape} for weight shape {arr.shape}"
        )
