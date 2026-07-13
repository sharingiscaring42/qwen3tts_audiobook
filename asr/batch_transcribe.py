#!/usr/bin/env python3
"""
Bulk-transcribe a whole directory tree of audio files via the Qwen3 ASR
Modal server.

Built for large corpora (hundreds of hours):
- Files are grouped into jobs of ~HOURS_PER_JOB audio hours so every GPU
  batch is full (all chunks of all files in a job are batched together).
- Prep (ffmpeg -> 16k mono opus) runs in a thread pool and is pipelined:
  the next groups are prepared/submitted while the GPU chews on the
  current one (the server processes jobs serially, max_containers=1).
- Resume: files whose transcript .txt already exists (non-empty) are
  skipped, so the script can be re-run after any failure.
- Transcripts mirror the input tree: <output-dir>/<relative_path>/<stem>.txt
- A progress CSV log is appended in the output dir.

Usage:
    python asr/batch_transcribe.py --input-dir input/audio/buddhadasa/talks \
        --output-dir output/asr/buddhadasa/talks --language Auto
    python asr/batch_transcribe.py ... --dry-run     # plan + duration scan only
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asr.asr_client import (
    AUDIO_EXTENSIONS,
    build_payload,
    poll_job,
    prepare_audio_b64,
    resolve_asr_base_url,
    submit_job,
)
from client.utils import load_env

HOURS_PER_JOB = 5.0        # audio hours per GPU job
MAX_JOBS_IN_FLIGHT = 3     # submitted-but-unfinished jobs (limits blob storage)
PREP_WORKERS = 8           # parallel ffmpeg transcodes
# Benchmark winner (A10, 131-min stress file, 2026-07): 120s chunks + batch 8
# gave 11.2x realtime. Bigger batches were SLOWER (autoregressive straggler
# stalling) and 300s chunks OOM the 22GB A10 at batch >=8.
BATCH_SIZE = 8             # GPU batch size (set from benchmark)
CHUNK_SECONDS = 120
MAX_NEW_TOKENS = 2048
POLL_INTERVAL = 15.0
JOB_TIMEOUT = 3600.0


def probe_duration_seconds(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


def clean_name(stem: str) -> str:
    """Turn a mangled source stem into a readable transcript name.

    Drops the leading playlist index ("01-"), the redundant trailing
    "_Buddhad_sa_Bhikkhu" author tag, and normalizes "_-_" separators.
    Does NOT touch diacritic-mangling inside titles (e.g. "n_p_nasati")
    to stay losslessly traceable to the source Pali terms.
    """
    s = re.sub(r"^\d{1,3}-", "", stem)
    s = s.replace("_-_", "_")
    s = re.sub(r"_Buddhad_?sa_Bhikkhu$", "", s)
    return s.strip("_") or stem


def _folder_rank(path: Path) -> int:
    """Lower = better-named folder to keep when audio is duplicated."""
    s = str(path)
    if "International_Retreat" in s:
        return 3  # year grouping (worst descriptive name)
    if any(x in s for x in (
        "Dhamma_Questions_and_Answers", "Dhamma_Teachings_spoken",
        "Special_Talks", "Wat_Pah", "Speaking_of",
    )):
        return 2  # generic compilation folders
    return 0      # individual talk-code folder (best)


def _content_hash(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dedup_by_content(files: list[Path]) -> list[Path]:
    """Keep one representative per byte-identical audio, preferring the
    best-named folder. The corpus files the same talk under a year-retreat
    folder AND its own talk folder (and sometimes a compilation folder);
    md5 dedup means we transcribe each distinct audio exactly once."""
    with ThreadPoolExecutor(max_workers=PREP_WORKERS) as pool:
        hashes = list(pool.map(_content_hash, files))
    groups: dict[str, list[Path]] = {}
    for path, h in zip(files, hashes):
        groups.setdefault(h, []).append(path)
    chosen: list[Path] = []
    dupes = 0
    for paths in groups.values():
        rep = sorted(paths, key=lambda p: (_folder_rank(p), len(str(p)), str(p)))[0]
        chosen.append(rep)
        dupes += len(paths) - 1
    if dupes:
        print(f"Content dedup: {len(files)} files -> {len(chosen)} unique "
              f"({dupes} byte-identical duplicates skipped)")
    return sorted(chosen)


def transcript_path(output_dir: Path, input_dir: Path, audio_file: Path) -> Path:
    rel = audio_file.relative_to(input_dir)
    return output_dir / rel.parent / f"{clean_name(audio_file.stem)}.txt"


def scan_files(input_dir: Path, output_dir: Path) -> tuple[list[tuple[Path, float]], int]:
    """Return ([(pending_file, duration_s)...], num_already_done)."""
    all_files = [
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    ]
    print(f"Found {len(all_files)} audio files; hashing to drop duplicates...")
    all_files = dedup_by_content(all_files)
    pending: list[tuple[Path, float]] = []
    done = 0
    print(f"Scanning {len(all_files)} unique audio files (ffprobe)...")
    with ThreadPoolExecutor(max_workers=PREP_WORKERS) as pool:
        durations = list(pool.map(probe_duration_seconds, all_files))
    for path, duration in zip(all_files, durations):
        out = transcript_path(output_dir, input_dir, path)
        if out.exists() and out.stat().st_size > 0:
            done += 1
            continue
        if duration <= 0:
            print(f"WARNING: could not probe duration, skipping: {path}")
            continue
        pending.append((path, duration))
    return pending, done


def group_files(pending: list[tuple[Path, float]], hours_per_job: float) -> list[list[tuple[Path, float]]]:
    groups: list[list[tuple[Path, float]]] = []
    current: list[tuple[Path, float]] = []
    current_seconds = 0.0
    limit = hours_per_job * 3600.0
    for path, duration in pending:
        if current and current_seconds + duration > limit:
            groups.append(current)
            current, current_seconds = [], 0.0
        current.append((path, duration))
        current_seconds += duration
    if current:
        groups.append(current)
    return groups


def prep_group(group: list[tuple[Path, float]]) -> list[str]:
    """Transcode all files of a group in parallel; returns base64 payloads."""
    with ThreadPoolExecutor(max_workers=PREP_WORKERS) as pool:
        results = list(pool.map(lambda item: prepare_audio_b64(item[0], compress=True), group))
    return [b64 for b64, _info in results]


def write_group_results(
    result: dict,
    group: list[tuple[Path, float]],
    input_dir: Path,
    output_dir: Path,
    log_writer,
) -> None:
    for (path, _duration), item in zip(group, result.get("results", [])):
        out = transcript_path(output_dir, input_dir, path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(item.get("text", ""), encoding="utf-8")
        log_writer.writerow(
            [
                str(path.relative_to(input_dir)),
                f"{item.get('audio_seconds', 0):.1f}",
                item.get("num_chunks", 0),
                item.get("language", ""),
                len(item.get("text", "")),
            ]
        )
        print(f"    wrote {out.relative_to(output_dir)} "
              f"[{item.get('language', '?')}, {item.get('audio_seconds', 0) / 60:.0f} min]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk transcription via the Qwen3 ASR Modal server.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--language", default="Auto")
    parser.add_argument("--endpoint", default=None)
    parser.add_argument("--hours-per-job", type=float, default=HOURS_PER_JOB)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--chunk-seconds", type=int, default=CHUNK_SECONDS)
    parser.add_argument("--max-jobs-in-flight", type=int, default=MAX_JOBS_IN_FLIGHT)
    parser.add_argument("--dry-run", action="store_true", help="Scan + plan only, no jobs submitted")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    pending, done = scan_files(input_dir, output_dir)
    total_seconds = sum(d for _, d in pending)
    groups = group_files(pending, args.hours_per_job)

    print("=" * 60)
    print(f"Already transcribed (skipped): {done}")
    print(f"Pending files: {len(pending)} | {total_seconds / 3600:.1f} audio hours")
    print(f"Jobs: {len(groups)} (~{args.hours_per_job:.1f} h audio each) | batch_size={args.batch_size}")
    print("=" * 60)

    if args.dry_run or not pending:
        if not pending:
            print("Nothing to do.")
        return

    env_data = load_env(str(ROOT / ".env"))
    base_url = resolve_asr_base_url(env_data, args.endpoint)
    print(f"Endpoint: {base_url}\n")

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "progress_log.csv"
    new_log = not log_path.exists()

    run_start = time.monotonic()
    processed_audio = 0.0
    gpu_processing = 0.0

    with open(log_path, "a", newline="") as log_file:
        log_writer = csv.writer(log_file)
        if new_log:
            log_writer.writerow(["file", "audio_seconds", "chunks", "language", "text_chars"])

        in_flight: list[tuple[str, list[tuple[Path, float]]]] = []  # (job_id, group)

        def drain_one() -> None:
            nonlocal processed_audio, gpu_processing
            job_id, group = in_flight.pop(0)
            group_hours = sum(d for _, d in group) / 3600
            print(f"  waiting on job {job_id} ({len(group)} files, {group_hours:.1f} h)...")
            try:
                result = poll_job(base_url, job_id, poll_interval=POLL_INTERVAL, timeout=JOB_TIMEOUT)
            except Exception as exc:
                print(f"  ERROR: job {job_id} failed: {exc}")
                print("  (files stay pending; re-run the script to retry them)")
                return
            if not result.get("success"):
                print(f"  ERROR: job {job_id}: {result.get('error')}")
                return
            write_group_results(result, group, input_dir, output_dir, log_writer)
            log_file.flush()
            processed_audio += float(result.get("total_audio_seconds", 0.0))
            gpu_processing += float(result.get("processing_seconds", 0.0))
            elapsed_h = (time.monotonic() - run_start) / 3600
            speed = processed_audio / gpu_processing if gpu_processing else 0.0
            print(f"  progress: {processed_audio / 3600:.1f}/{total_seconds / 3600:.1f} audio h "
                  f"| gpu {gpu_processing / 3600:.2f} h | {speed:.0f}x realtime | wall {elapsed_h:.2f} h")

        for i, group in enumerate(groups, 1):
            group_hours = sum(d for _, d in group) / 3600
            print(f"[group {i}/{len(groups)}] prepping {len(group)} files ({group_hours:.1f} h audio)...")
            audios_base64 = prep_group(group)
            payload = build_payload(
                audios_base64,
                language=args.language,
                chunk_seconds=args.chunk_seconds,
                batch_size=args.batch_size,
                max_new_tokens=MAX_NEW_TOKENS,
            )
            job_id = submit_job(base_url, payload)
            print(f"[group {i}/{len(groups)}] submitted job {job_id}")
            in_flight.append((job_id, group))

            while len(in_flight) >= args.max_jobs_in_flight:
                drain_one()

        while in_flight:
            drain_one()

    wall_h = (time.monotonic() - run_start) / 3600
    print("\n" + "=" * 60)
    print(f"DONE: {processed_audio / 3600:.1f} audio hours in {wall_h:.2f} wall hours")
    if gpu_processing:
        print(f"GPU processing: {gpu_processing / 3600:.2f} h "
              f"({processed_audio / gpu_processing:.0f}x realtime)")
    print(f"Transcripts: {output_dir}")
    print(f"Log: {log_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
