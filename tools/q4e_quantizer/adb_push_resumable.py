#!/usr/bin/env python3
"""Resumable chunked ADB file pusher for large .q4e model artifacts.

Splits transfers into chunk-mb (default 2048 MiB) slices, pushes each slice
to `<remote>.part`, verifies byte counts, and atomically appends on the device
so interrupted transfers resume from the last committed chunk boundary.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

COPY_BUF_BYTES = 16 * 1024 * 1024


def adb_cmd(serial: str | None, args: list[str], capture: bool = False) -> subprocess.CompletedProcess[str]:
    cmd = ["adb"]
    if serial:
        cmd.extend(["-s", serial])
    cmd.extend(args)
    return subprocess.run(
        cmd,
        check=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=capture,
    )


def get_remote_size(serial: str | None, remote_path: str) -> int:
    q = shlex.quote(remote_path)
    res = adb_cmd(serial, ["shell", f"if [ -f {q} ]; then stat -c %s {q}; else echo 0; fi"], capture=True)
    text = res.stdout.strip().splitlines()
    if not text:
        return 0
    return int(text[-1].strip())


def write_local_slice(src_path: Path, offset: int, length: int, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with open(src_path, "rb") as fin, open(dst_path, "wb") as fout:
        fin.seek(offset)
        rem = length
        while rem > 0:
            buf = fin.read(min(COPY_BUF_BYTES, rem))
            if not buf:
                raise EOFError(f"Unexpected EOF reading {src_path} at offset {offset + (length - rem)}")
            fout.write(buf)
            rem -= len(buf)


def push_resumable(serial: str | None, local_path: Path, remote_path: str, chunk_mb: int) -> None:
    if not local_path.is_file():
        raise FileNotFoundError(f"Local file not found: {local_path}")
    if chunk_mb <= 0:
        raise ValueError(f"--chunk-mb must be > 0, got {chunk_mb}")

    total_bytes = local_path.stat().st_size
    chunk_bytes = chunk_mb * 1024 * 1024
    part_remote = remote_path + ".part"

    remote_dir = remote_path.rsplit("/", 1)[0] if "/" in remote_path else "."
    adb_cmd(serial, ["shell", f"mkdir -p {shlex.quote(remote_dir)} && rm -f {shlex.quote(part_remote)}"])

    remote_sz = get_remote_size(serial, remote_path)
    if remote_sz == total_bytes:
        print(f"[SKIP] {remote_path} already complete ({total_bytes:,} bytes)", flush=True)
        return

    aligned_sz = (min(remote_sz, total_bytes) // chunk_bytes) * chunk_bytes
    if remote_sz != aligned_sz:
        if aligned_sz == 0:
            print(f"[RESET] Removing unaligned partial {remote_path} ({remote_sz:,} bytes)", flush=True)
            adb_cmd(serial, ["shell", f"rm -f {shlex.quote(remote_path)}"])
        else:
            print(
                f"[TRUNCATE] Aligning {remote_path} from {remote_sz:,} -> {aligned_sz:,} bytes",
                flush=True,
            )
            adb_cmd(serial, ["shell", f"truncate -s {aligned_sz} {shlex.quote(remote_path)}"])
        remote_sz = aligned_sz

    repo_root = Path(__file__).resolve().parents[2]
    tmp_chunk = repo_root / "build" / "tmp_adb_chunk.bin"
    t_all = time.monotonic()
    bytes_transferred_now = 0

    try:
        offset = remote_sz
        total_chunks = (total_bytes + chunk_bytes - 1) // chunk_bytes
        while offset < total_bytes:
            chunk_idx = (offset // chunk_bytes) + 1
            chunk_len = min(chunk_bytes, total_bytes - offset)

            t_chunk = time.monotonic()
            write_local_slice(local_path, offset, chunk_len, tmp_chunk)

            adb_cmd(serial, ["push", str(tmp_chunk), part_remote])
            got_part = get_remote_size(serial, part_remote)
            if got_part != chunk_len:
                raise RuntimeError(
                    f"Chunk size mismatch on {part_remote}: expected {chunk_len}, got {got_part}"
                )

            adb_cmd(
                serial,
                ["shell", f"cat {shlex.quote(part_remote)} >> {shlex.quote(remote_path)} && rm -f {shlex.quote(part_remote)}"],
            )
            new_remote_sz = get_remote_size(serial, remote_path)
            if new_remote_sz != offset + chunk_len:
                raise RuntimeError(
                    f"Appended size mismatch on {remote_path}: expected {offset + chunk_len}, got {new_remote_sz}"
                )

            offset = new_remote_sz
            bytes_transferred_now += chunk_len
            dt = max(time.monotonic() - t_chunk, 1e-6)
            mb_s = (chunk_len / (1024 * 1024)) / dt
            pct = 100.0 * offset / total_bytes
            elapsed = max(time.monotonic() - t_all, 1e-6)
            avg_bps = bytes_transferred_now / elapsed
            eta_s = (total_bytes - offset) / avg_bps if avg_bps > 0 else 0.0
            print(
                f"[Chunk {chunk_idx}/{total_chunks}] {offset:,} / {total_bytes:,} B "
                f"({pct:.1f}%) | {mb_s:.1f} MiB/s | ETA {eta_s:.0f}s",
                flush=True,
            )
    finally:
        if tmp_chunk.exists():
            try:
                tmp_chunk.unlink()
            except OSError:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Resumable chunked ADB file pusher")
    parser.add_argument("--serial", default=None, help="ADB device serial")
    parser.add_argument("--local", required=True, help="Local source file path")
    parser.add_argument("--remote", required=True, help="Remote destination path on Android")
    parser.add_argument("--chunk-mb", type=int, default=2048, help="Chunk size in MiB (default: 2048)")
    args = parser.parse_args()

    push_resumable(args.serial, Path(args.local), args.remote, args.chunk_mb)
    return 0


if __name__ == "__main__":
    sys.exit(main())
