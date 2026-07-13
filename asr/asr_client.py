#!/usr/bin/env python3
"""
Client for the Qwen3 ASR Modal server.

Also used as a library by the web UI (web/app.py).

Optimized for big audio (30-60+ min) and many files:
- Inputs are transcoded locally with ffmpeg to 16 kHz mono ogg/opus (~24 kbps),
  so an hour of audio uploads as ~11 MB instead of a ~100+ MB WAV. The ASR
  model only "hears" 16 kHz mono anyway, so this loses nothing.
- All files are submitted as ONE async job (POST /jobs); the server splits
  every file into ~5 min chunks at low-energy boundaries and batches all
  chunks together on the GPU, then the client polls until done.

Usage:
    python asr/asr_client.py path/to/audio.mp3
    python asr/asr_client.py file1.mp3 file2.m4a some_dir/ --language English
    python asr/asr_client.py long_lecture.m4a --output-dir output/asr/lecture
"""
from __future__ import annotations

import argparse
import base64
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from client.utils import load_env

# ---------------------------------------------------------------------------
# CONFIG (defaults; all overridable via CLI flags)
# ---------------------------------------------------------------------------
LANGUAGE = "Auto"          # "Auto", "English", "French", ...
CHUNK_SECONDS = 300        # server-side split size for long audio
BATCH_SIZE = 8             # chunks decoded in parallel on the GPU (A10)
MAX_NEW_TOKENS = 2048      # generation budget per chunk
POLL_INTERVAL_SECONDS = 5.0
POLL_TIMEOUT_SECONDS = 3600.0
OPUS_BITRATE = "24k"       # upload compression bitrate

AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus",
    ".wma", ".webm", ".mp4", ".mkv", ".mov",
}


# ---------------------------------------------------------------------------
# Endpoint resolution
# ---------------------------------------------------------------------------

def resolve_asr_base_url(env_data: dict[str, str], override: str | None = None) -> str:
    """Return the ASR API base URL (the single asgi endpoint, no trailing route)."""
    if override and override.strip():
        return override.strip().rstrip("/")
    url = env_data.get("ASR_ENDPOINT_URL", "").strip()
    if not url:
        raise ValueError(
            "Missing ASR endpoint. Set ASR_ENDPOINT_URL in .env "
            "(the asgi app URL from `modal deploy asr/modal_asr_server.py`)."
        )
    return url.rstrip("/")


# ---------------------------------------------------------------------------
# Audio preparation (upload compression)
# ---------------------------------------------------------------------------

def prepare_audio_b64(path: str | Path, compress: bool = True) -> tuple[str, str]:
    """Return (audio_base64, info) for one file.

    With compress=True, transcode to 16 kHz mono ogg/opus via ffmpeg so long
    files upload fast. Falls back to raw bytes if ffmpeg is unavailable.
    """
    path = Path(path)
    raw_size_mb = path.stat().st_size / 1024 / 1024

    if compress:
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-i", str(path),
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "libopus",
            "-b:a", OPUS_BITRATE,
            "-f", "ogg",
            "pipe:1",
        ]
        try:
            result = subprocess.run(command, capture_output=True)
            if result.returncode == 0 and result.stdout:
                sent_mb = len(result.stdout) / 1024 / 1024
                info = f"{path.name}: {raw_size_mb:.1f} MB -> {sent_mb:.1f} MB (opus 16k mono)"
                return base64.b64encode(result.stdout).decode("utf-8"), info
            print(f"WARNING: ffmpeg transcode failed for {path.name}, sending raw bytes. "
                  f"stderr: {result.stderr.decode(errors='replace').strip()[:200]}")
        except FileNotFoundError:
            print("WARNING: ffmpeg not found, sending raw bytes.")

    info = f"{path.name}: {raw_size_mb:.1f} MB (raw)"
    return base64.b64encode(path.read_bytes()).decode("utf-8"), info


def collect_audio_files(inputs: list[str | Path]) -> list[Path]:
    """Expand files/directories into a sorted list of audio files."""
    files: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files.extend(
                child for child in sorted(p.iterdir())
                if child.is_file() and child.suffix.lower() in AUDIO_EXTENSIONS
            )
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"Input not found: {p}")
    if not files:
        raise ValueError("No audio files found in the given inputs.")
    return files


# ---------------------------------------------------------------------------
# Server communication (single asgi endpoint, job-based for long audio)
# ---------------------------------------------------------------------------

def build_payload(
    audios_base64: list[str],
    language: str = LANGUAGE,
    chunk_seconds: int = CHUNK_SECONDS,
    batch_size: int = BATCH_SIZE,
    max_new_tokens: int = MAX_NEW_TOKENS,
    context: str = "",
) -> dict:
    return {
        "audios_base64": audios_base64,
        "language": language,
        "chunk_seconds": int(chunk_seconds),
        "batch_size": int(batch_size),
        "max_new_tokens": int(max_new_tokens),
        "context": context,
    }


def submit_job(base_url: str, payload: dict) -> str:
    """POST /jobs and return the job_id."""
    response = requests.post(f"{base_url}/jobs", json=payload, timeout=600)
    response.raise_for_status()
    data = response.json()
    job_id = data.get("job_id")
    if not job_id:
        raise RuntimeError(f"Server did not return a job_id: {data}")
    return job_id


def poll_job(
    base_url: str,
    job_id: str,
    poll_interval: float = POLL_INTERVAL_SECONDS,
    timeout: float = POLL_TIMEOUT_SECONDS,
    log=None,
) -> dict:
    """Poll GET /jobs/{id} until done. Returns the transcription result dict."""
    start = time.monotonic()
    while True:
        elapsed = time.monotonic() - start
        if elapsed > timeout:
            raise TimeoutError(f"Job {job_id} still pending after {timeout:.0f}s")

        try:
            response = requests.get(f"{base_url}/jobs/{job_id}", timeout=120)
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.RequestException as exc:
            if log:
                log(f"poll error (retrying): {exc}")
            time.sleep(poll_interval)
            continue

        status = data.get("status")
        if status == "done":
            return data["result"]
        if status == "error":
            raise RuntimeError(f"Job {job_id} failed: {data.get('error')}")
        if log:
            log(f"waiting... {elapsed:.0f}s elapsed (GPU may be cold-starting)")
        time.sleep(poll_interval)


def transcribe_sync(base_url: str, payload: dict) -> dict:
    """POST /transcribe (synchronous). Only for short audio."""
    response = requests.post(f"{base_url}/transcribe", json=payload, timeout=900)
    response.raise_for_status()
    return response.json()


def transcribe_files(
    base_url: str,
    files: list[Path],
    language: str = LANGUAGE,
    chunk_seconds: int = CHUNK_SECONDS,
    batch_size: int = BATCH_SIZE,
    max_new_tokens: int = MAX_NEW_TOKENS,
    context: str = "",
    compress: bool = True,
    sync: bool = False,
    poll_interval: float = POLL_INTERVAL_SECONDS,
    log=print,
) -> dict:
    """Prepare, submit and wait for transcription of one or many files.

    Returns the server result dict; result["results"][i] matches files[i].
    """
    log(f"Preparing {len(files)} file(s) for upload...")
    audios_base64 = []
    for path in files:
        b64, info = prepare_audio_b64(path, compress=compress)
        audios_base64.append(b64)
        log(f"  {info}")

    payload = build_payload(
        audios_base64,
        language=language,
        chunk_seconds=chunk_seconds,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        context=context,
    )

    upload_start = time.monotonic()
    if sync:
        log("Submitting synchronous request...")
        result = transcribe_sync(base_url, payload)
    else:
        log("Submitting job...")
        job_id = submit_job(base_url, payload)
        log(f"Job submitted: {job_id} (uploaded in {time.monotonic() - upload_start:.1f}s)")
        result = poll_job(base_url, job_id, poll_interval=poll_interval, log=log)

    if not result.get("success", False):
        raise RuntimeError(f"Transcription failed: {result.get('error', 'Unknown error')}")
    return result


def write_transcripts(result: dict, files: list[Path], output_dir: Path, log=print) -> list[Path]:
    """Write one .txt per input file. Returns the written paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for path, item in zip(files, result.get("results", [])):
        out = output_dir / f"{path.stem}.txt"
        out.write_text(item.get("text", ""), encoding="utf-8")
        log(
            f"  {out} | language={item.get('language', '?')} "
            f"| audio={item.get('audio_seconds', 0) / 60:.1f} min "
            f"| chunks={item.get('num_chunks', 0)}"
        )
        written.append(out)
    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe audio via the Qwen3 ASR Modal server.")
    parser.add_argument("inputs", nargs="+", help="Audio file(s) and/or directory(ies)")
    parser.add_argument("--language", default=LANGUAGE, help='Language ("Auto", "English", "French", ...)')
    parser.add_argument("--endpoint", default=None, help="ASR base URL override (else ASR_ENDPOINT_URL from .env)")
    parser.add_argument("--output-dir", default=None, help="Transcript output dir (default output/asr/<first stem>)")
    parser.add_argument("--chunk-seconds", type=int, default=CHUNK_SECONDS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--context", default="", help="Optional biasing context (names, jargon, ...)")
    parser.add_argument("--no-compress", action="store_true", help="Upload raw bytes instead of 16k mono opus")
    parser.add_argument("--sync", action="store_true", help="Use POST /transcribe instead of the job queue (short audio only)")
    args = parser.parse_args()

    env_data = load_env(str(ROOT / ".env"))
    base_url = resolve_asr_base_url(env_data, args.endpoint)
    files = collect_audio_files(args.inputs)

    output_dir = Path(args.output_dir) if args.output_dir else ROOT / "output" / "asr" / files[0].stem

    print("=" * 60)
    print(f"Endpoint: {base_url}")
    print(f"Files: {len(files)} | language={args.language}")
    print("=" * 60)

    start = time.monotonic()
    result = transcribe_files(
        base_url,
        files,
        language=args.language,
        chunk_seconds=args.chunk_seconds,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        context=args.context,
        compress=not args.no_compress,
        sync=args.sync,
    )
    roundtrip = time.monotonic() - start

    print("\nTranscripts:")
    write_transcripts(result, files, output_dir)

    total_audio = float(result.get("total_audio_seconds", 0.0))
    processing = float(result.get("processing_seconds", 0.0))
    print("\n" + "=" * 60)
    print(f"Audio: {total_audio / 60:.1f} min | GPU processing: {processing:.1f}s | roundtrip: {roundtrip:.1f}s")
    if processing > 0:
        print(f"GPU speed: {total_audio / processing:.1f}x realtime")
    print(f"Saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
