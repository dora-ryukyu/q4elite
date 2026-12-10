#!/usr/bin/env python3
"""Resumable parallel downloader for HuggingFace Qwen4-35B-A3B-FP8 shards."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


METADATA_FILES = {
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tiktoken.model",
    "model.safetensors.index.json",
}


def fetch_repo_manifest(repo: str, timeout: int = 30) -> list[tuple[str, int]]:
    """Query HF API with blobs=true and return ordered [(filename, size_bytes)] to download."""
    url = f"https://huggingface.co/api/models/{repo}?blobs=true"
    resp = requests.get(url, headers={"User-Agent": "q4elite-downloader/1.0"}, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    files: list[tuple[str, int]] = []
    for sib in data.get("siblings", []):
        name = sib.get("rfilename", "")
        if not name:
            continue
        if name in METADATA_FILES or name.endswith(".safetensors"):
            size = sib.get("size")
            if size is None and isinstance(sib.get("lfs"), dict):
                size = sib["lfs"].get("size")
            files.append((name, int(size) if size is not None else -1))

    # Ensure metadata files first, then shards sorted naturally
    meta = sorted([(n, s) for n, s in files if n in METADATA_FILES], key=lambda x: x[0])
    shards = sorted([(n, s) for n, s in files if n.endswith(".safetensors")], key=lambda x: x[0])
    return meta + shards


class ProgressTracker:
    def __init__(self, total_bytes: int, total_shards: int, log_path: Path | None) -> None:
        self.total_bytes = max(total_bytes, 1)
        self.total_shards = total_shards
        self.log_path = log_path
        self.mu = threading.Lock()
        self.session_bytes = 0
        self.initial_bytes = 0
        self.completed_shards = 0
        self.failed_files: list[str] = []
        self.t0 = time.monotonic()
        self.stop_ev = threading.Event()
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text("", encoding="utf-8")

    def add_initial(self, n: int) -> None:
        with self.mu:
            self.initial_bytes += n

    def add_bytes(self, n: int) -> None:
        with self.mu:
            self.session_bytes += n

    def mark_shard_done(self) -> None:
        with self.mu:
            self.completed_shards += 1

    def mark_failed(self, name: str) -> None:
        with self.mu:
            self.failed_files.append(name)

    def format_line(self) -> str:
        with self.mu:
            now = time.monotonic()
            dt = max(now - self.t0, 1e-3)
            cur = self.initial_bytes + self.session_bytes
            pct = 100.0 * cur / self.total_bytes
            mb_s = (self.session_bytes / 1e6) / dt
            rem = max(self.total_bytes - cur, 0)
            if mb_s > 0.05:
                eta_s = int(rem / (mb_s * 1e6))
                hh, mm = divmod(eta_s // 60, 60)
                ss = eta_s % 60
                eta_str = f"{hh:02d}:{mm:02d}:{ss:02d}"
            else:
                eta_str = "--:--:--"
            return (
                f"[DL] shards={self.completed_shards}/{self.total_shards} | "
                f"total={cur / 1e9:.2f}/{self.total_bytes / 1e9:.2f} GB ({pct:.1f}%) | "
                f"speed={mb_s:.2f} MB/s | ETA={eta_str}"
            )

    def log_msg(self, msg: str) -> None:
        print(msg, flush=True)
        if self.log_path is not None:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(msg + "\n")

    def run_reporter(self, interval_s: float = 15.0) -> None:
        while not self.stop_ev.wait(interval_s):
            self.log_msg(self.format_line())


def resolve_remote_size(session: requests.Session, url: str) -> int:
    r = session.head(url, allow_redirects=True, timeout=30)
    r.raise_for_status()
    return int(r.headers.get("Content-Length", -1))


def download_one_file(
    repo: str,
    rel_name: str,
    expected_size: int,
    out_dir: Path,
    tracker: ProgressTracker,
    is_shard: bool,
) -> None:
    final_path = out_dir / rel_name
    final_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = Path(str(final_path) + ".part")
    url = f"https://huggingface.co/{repo}/resolve/main/{rel_name}"

    session = requests.Session()
    session.headers.update({"User-Agent": "q4elite-downloader/1.0"})

    if expected_size < 0:
        expected_size = resolve_remote_size(session, url)

    if final_path.is_file() and expected_size >= 0 and final_path.stat().st_size == expected_size:
        tracker.add_initial(expected_size)
        if is_shard:
            tracker.mark_shard_done()
        return

    existing_part = part_path.stat().st_size if part_path.is_file() else 0
    if expected_size >= 0 and existing_part == expected_size:
        os.replace(part_path, final_path)
        tracker.add_initial(expected_size)
        if is_shard:
            tracker.mark_shard_done()
        return
    if expected_size >= 0 and existing_part > expected_size:
        part_path.unlink(missing_ok=True)
        existing_part = 0
    if existing_part > 0:
        tracker.add_initial(existing_part)

    max_attempts = 12
    for attempt in range(max_attempts):
        cur = part_path.stat().st_size if part_path.is_file() else 0
        headers = {"Range": f"bytes={cur}-"} if cur > 0 else {}
        try:
            with session.get(url, headers=headers, stream=True, allow_redirects=True, timeout=(20, 60)) as r:
                if r.status_code in (401, 403, 404):
                    raise RuntimeError(f"HTTP {r.status_code} for {url}")
                if r.status_code == 416 and expected_size >= 0 and cur >= expected_size:
                    break
                r.raise_for_status()

                append_mode = (r.status_code == 206 and cur > 0)
                if cur > 0 and r.status_code == 200:
                    # Server ignored Range; restart from 0
                    tracker.add_initial(-cur)
                    cur = 0
                    append_mode = False

                mode = "ab" if append_mode else "wb"
                with open(part_path, mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        tracker.add_bytes(len(chunk))

            got = part_path.stat().st_size
            if expected_size < 0 or got == expected_size:
                os.replace(part_path, final_path)
                if is_shard:
                    tracker.mark_shard_done()
                tracker.log_msg(f"[DONE] {rel_name} ({got / 1e6:.2f} MB)")
                return
            raise IOError(f"Incomplete download for {rel_name}: got {got} != expected {expected_size}")
        except RuntimeError:
            tracker.mark_failed(rel_name)
            raise
        except Exception as exc:
            wait_s = min(60, 2 ** min(attempt + 1, 6))
            tracker.log_msg(f"[RETRY {attempt + 1}/{max_attempts}] {rel_name}: {exc} (wait {wait_s}s)")
            time.sleep(wait_s)

    tracker.mark_failed(rel_name)
    raise RuntimeError(f"Exhausted retries downloading {rel_name}")


def main() -> None:
    p = argparse.ArgumentParser(description="Resumable parallel downloader for Qwen4-35B-A3B-FP8")
    p.add_argument("--repo", default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--out-dir", type=Path, default=Path("models/Qwen4-35B-A3B-FP8"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--log", type=Path, default=Path("logs/download_qwen4_fp8.log"))
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = fetch_repo_manifest(args.repo)
    meta = [(n, s) for n, s in manifest if n in METADATA_FILES]
    shards = [(n, s) for n, s in manifest if n.endswith(".safetensors")]
    total_bytes = sum(s for _, s in manifest if s > 0)

    tracker = ProgressTracker(total_bytes=total_bytes, total_shards=len(shards), log_path=args.log)
    tracker.log_msg(
        f"Starting download: repo={args.repo} files={len(manifest)} "
        f"(shards={len(shards)}, total={total_bytes / 1e9:.2f} GB, workers={args.workers})"
    )

    # Save manifest snapshot locally for diagnostics
    (args.out_dir / "_download_manifest.json").write_text(
        json.dumps([{"file": n, "bytes": s} for n, s in manifest], indent=2),
        encoding="utf-8",
    )

    # 1. Small metadata files sequentially first
    for name, sz in meta:
        download_one_file(args.repo, name, sz, args.out_dir, tracker, is_shard=False)
    tracker.log_msg(f"Metadata complete ({len(meta)} files). Launching shard workers...")

    # 2. Shards in parallel
    rep_thread = threading.Thread(target=tracker.run_reporter, args=(15.0,), daemon=True)
    rep_thread.start()

    try:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [
                pool.submit(download_one_file, args.repo, name, sz, args.out_dir, tracker, True)
                for name, sz in shards
            ]
            for fut in as_completed(futs):
                fut.result()
    finally:
        tracker.stop_ev.set()
        rep_thread.join(timeout=2.0)

    tracker.log_msg("ALL FILES DOWNLOADED SUCCESSFULLY: " + tracker.format_line())


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"FATAL DOWNLOAD ERROR: {e}", file=sys.stderr, flush=True)
        sys.exit(1)
