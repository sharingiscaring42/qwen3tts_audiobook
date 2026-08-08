import argparse
import sys
from datetime import datetime
from pathlib import Path

import requests

from book_extract import extract_book, write_extract_json, write_summary_txt
from utils import (
    Tee,
    card_defaults,
    fetch_server_settings,
    load_env,
    read_audio_b64,
    read_text_file,
    run_generation,
    split_text,
)

_env = load_env()

# A10 24GB   1/RTF 9x       Modal: 1.10$ -> 0.13 $/h        fal.ai:  N/A
# A100 40GB  1/RTF 18x      Modal: 2.10$ -> 0.12 $/h        fal.ai:  0.99$ -> 0.055 $/h
# H100 80GB  1/RTF 36x      Modal: 3.95$ -> 0.11 $/h        fal.ai:  1.89$ -> 0.0525 $/h
# ============================================
# CONFIG - EDIT THESE VALUES
# ============================================

CARD = "A10"
USE_LOCAL = False

REFERENCE_AUDIO_PATH = "ref/jeff_hays_0/ref_audio.wav"
REFERENCE_TEXT_PATH = "ref/jeff_hays_0/ref_text.txt"
LANGUAGE = "English"

# REFERENCE_AUDIO_PATH = "ref/herve_lacroix/ref_audio.wav"
# REFERENCE_TEXT_PATH = "ref/herve_lacroix/ref_text.txt"
# LANGUAGE = "French"

TARGET_SECONDS, CHARS_PER_SECOND, MAX_CHUNK_MULTIPLIER, BATCH_SIZE = card_defaults(CARD, LANGUAGE)

# Cap generation length per request (hard cap on output length)
MAX_NEW_TOKENS = 2048
# Defer long generations for retry in later batches
RETRY_ON_LONG_AUDIO = True
MAX_AUDIO_SECONDS = 120
RETRY_MAX_NEW_TOKENS = 1500
RETRY_BATCH_SIZE = 8

# Output directory and base filename
OUTPUT_DIR = "output/book"
OUTPUT_BASENAME = "book"

# Modal endpoint URL
ENDPOINT_URL = _env.get(f"ENDPOINT_URL_{CARD}", "https://your-endpoint.modal.run")
SETTING_URL = _env.get(f"SETTING_URL_{CARD}", ENDPOINT_URL)

LOCAL_ENDPOINT_URL = _env.get("LOCAL_ENDPOINT_URL", "http://localhost:8000/generate")
LOCAL_SETTING_URL = _env.get("LOCAL_SETTING_URL", "http://localhost:8000/settings")

if USE_LOCAL:
    ENDPOINT_URL = LOCAL_ENDPOINT_URL
    SETTING_URL = LOCAL_SETTING_URL

# ============================================
# END CONFIG
# ============================================


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch voice cloning from EPUB/PDF")
    parser.add_argument("--input", required=True)
    parser.add_argument("--start-chapter", type=int, default=1)
    parser.add_argument("--end-chapter", type=int)
    parser.add_argument("--concat", action="store_true", help="After generating, fuse chunks into per-chapter files + a full .m4b with chapter markers")
    parser.add_argument("--format", choices=["ogg", "m4a"], default="ogg", help="Per-chapter audio format when --concat (default: ogg)")
    parser.add_argument("--bitrate", default="48k", help="Final audio bitrate when --concat (default: 48k)")
    parser.add_argument("--speed", help="Also emit speed-adjusted copies of the final audio, e.g. 0.8 or 80%% (implies --concat)")
    args = parser.parse_args()

    from audio_speed import parse_speed
    speed_factor = None
    if args.speed:
        try:
            speed_factor = parse_speed(args.speed)
        except ValueError as exc:
            print(f"ERROR: bad --speed: {exc}")
            return 2
    do_concat = args.concat or bool(speed_factor and speed_factor != 1.0)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    book_name = Path(args.input).stem
    base_output_dir = Path(OUTPUT_DIR) / book_name
    intermediary_dir = base_output_dir / "intermediary_audio"
    final_dir = base_output_dir / "final_audio"
    output_basename = book_name
    base_output_dir.mkdir(parents=True, exist_ok=True)
    intermediary_dir.mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)
    Path("result").mkdir(exist_ok=True)
    log_path = Path("result") / f"run_settings_book_{timestamp}.txt"
    total_audio_seconds = 0.0
    total_processing_seconds = 0.0

    with open(log_path, "w") as log_file:
        original_stdout = sys.stdout
        sys.stdout = Tee(log_file, original_stdout)
        try:
            print(f"Run timestamp: {timestamp}")
            print(f"Settings log: {log_path}")
            print(f"Input file: {args.input}")
            print()

            print("Server settings:")
            try:
                server_settings = fetch_server_settings(SETTING_URL)
                for key, value in server_settings.items():
                    print(f"{key}: {value}")
            except requests.RequestException as exc:
                print(f"ERROR: Failed to fetch server settings: {exc}")
            print()

            print("Client settings:")
            print(f"CARD = {CARD}")
            print(f"LANGUAGE = {LANGUAGE}")
            print(f"TARGET_SECONDS = {TARGET_SECONDS}")
            print(f"CHARS_PER_SECOND = {CHARS_PER_SECOND}")
            print(f"MAX_CHUNK_MULTIPLIER = {MAX_CHUNK_MULTIPLIER}")
            print(f"BATCH_SIZE = {BATCH_SIZE}")
            print(f"MAX_NEW_TOKENS = {MAX_NEW_TOKENS}")
            print(f"RETRY_ON_LONG_AUDIO = {RETRY_ON_LONG_AUDIO}")
            print(f"MAX_AUDIO_SECONDS = {MAX_AUDIO_SECONDS}")
            print(f"RETRY_MAX_NEW_TOKENS = {RETRY_MAX_NEW_TOKENS}")
            print(f"RETRY_BATCH_SIZE = {RETRY_BATCH_SIZE}")
            print()

            audio_path = Path(REFERENCE_AUDIO_PATH)
            if not audio_path.exists():
                print(f"ERROR: Reference audio not found: {audio_path}")
                return 1

            text_path = Path(REFERENCE_TEXT_PATH)
            if not text_path.exists():
                print(f"ERROR: Reference text not found: {text_path}")
                return 1

            print("Reading reference audio...")
            ref_audio_base64 = read_audio_b64(audio_path)
            print(f"Audio encoded: {len(ref_audio_base64)} characters")

            print("Reading reference text...")
            ref_text = read_text_file(text_path)
            print(f"Reference text length: {len(ref_text)} characters")

            print("Extracting book...")
            extract = extract_book(args.input)
            extract_path = base_output_dir / "extract.json"
            summary_path = base_output_dir / "summary.txt"
            write_extract_json(extract, str(extract_path))
            write_summary_txt(extract["chapters"], str(summary_path))
            print(f"Extract saved: {extract_path}")
            print(f"Summary saved: {summary_path}")

            chapters = extract["chapters"]
            start_index = max(1, args.start_chapter)
            end_index = args.end_chapter or len(chapters)
            end_index = min(end_index, len(chapters))
            selected = [c for c in chapters if start_index <= c["index"] <= end_index]

            if not selected:
                print("ERROR: No chapters selected")
                return 1

            print(f"Selected chapters: {start_index}..{end_index} (total {len(selected)})")

            chunks = []
            chapter_spans = []  # (chapter_index, title, start_idx, end_idx) 1-based inclusive
            for chapter in selected:
                chapter_chunks = split_text(chapter["text"], TARGET_SECONDS, CHARS_PER_SECOND, MAX_CHUNK_MULTIPLIER)
                if not chapter_chunks:
                    continue
                start_idx = len(chunks) + 1
                chunks.extend(chapter_chunks)
                chapter_spans.append((chapter["index"], chapter.get("title") or "", start_idx, len(chunks)))

            print(f"Split into {len(chunks)} chunk(s)")

            # Checkpoint: find already-completed chunks
            done_set: set[int] = set()
            for p in intermediary_dir.glob(f"{output_basename}_*.wav"):
                suffix = p.stem.rsplit("_", 1)[-1]
                if suffix.isdigit():
                    done_set.add(int(suffix))
            if done_set:
                print(f"Checkpoint: {len(done_set)} chunk(s) already done, skipping.")

            # Build (1-based index, text) for pending chunks only
            pending = [(i + 1, t) for i, t in enumerate(chunks) if (i + 1) not in done_set]
            if not pending:
                print("All chunks already complete; skipping generation.")
                if not do_concat:
                    return 0
            else:
                print(f"Generating {len(pending)} of {len(chunks)} chunk(s).")

                total_audio_seconds, total_processing_seconds = run_generation(
                    endpoint_url=ENDPOINT_URL,
                    pending=pending,
                    total_chunks=len(chunks),
                    ref_audio_base64=ref_audio_base64,
                    ref_text=ref_text,
                    language=LANGUAGE,
                    batch_size=BATCH_SIZE,
                    output_dir=intermediary_dir,
                    output_basename=output_basename,
                    max_new_tokens=MAX_NEW_TOKENS,
                    retry_on_long_audio=RETRY_ON_LONG_AUDIO,
                    max_audio_seconds=MAX_AUDIO_SECONDS,
                    retry_max_new_tokens=RETRY_MAX_NEW_TOKENS,
                    retry_batch_size=RETRY_BATCH_SIZE,
                )

            if do_concat:
                import re
                from book_audio_concat import concat_files, concat_with_chapters

                produced_finals = []  # paths to speed-adjust afterwards

                # Resolve chunk files per chapter (in order), for both outputs below.
                chapter_groups = []  # (chapter_index, display_title, [wav paths])
                for cidx, title, start_idx, end_idx in chapter_spans:
                    files = [
                        intermediary_dir / f"{output_basename}_{i}.wav"
                        for i in range(start_idx, end_idx + 1)
                    ]
                    files = [f for f in files if f.exists()]
                    display_title = title or f"Chapter {cidx}"
                    chapter_groups.append((cidx, display_title, files))

                # 1) One fused file per chapter (in the chosen --format).
                print()
                print("=" * 60)
                print(f"Fusing one file per chapter ({len(chapter_groups)} chapter(s))...")
                chapters_skipped = 0
                for cidx, title, files in chapter_groups:
                    if not files:
                        print(f"  Chapter {cidx:02d}: no chunks found, skipping.")
                        continue
                    slug = re.sub(r"[^a-zA-Z0-9]+", "_", title).strip("_")[:40]
                    suffix = f"_{slug}" if slug else ""
                    final_path = final_dir / f"{output_basename}_ch{cidx:02d}{suffix}.{args.format}"
                    if final_path.exists():
                        chapters_skipped += 1
                        produced_finals.append(final_path)
                        continue
                    try:
                        count = concat_files(files, final_path, fmt=args.format, bitrate=args.bitrate)
                        print(f"  Chapter {cidx:02d}: {count} chunk(s) -> {final_path}")
                        produced_finals.append(final_path)
                    except Exception as exc:
                        print(f"  Chapter {cidx:02d}: concat failed: {exc}")
                if chapters_skipped:
                    print(f"  ({chapters_skipped} chapter(s) already fused, skipped.)")

                # 2) One full audiobook file with embedded chapter markers (.m4b).
                full_path = final_dir / f"{output_basename}_full.m4b"
                if full_path.exists():
                    print(f"Full audiobook already exists, skipping: {full_path}")
                    produced_finals.append(full_path)
                else:
                    print("Building full audiobook with embedded chapter markers...")
                    try:
                        n_chunks, n_chapters = concat_with_chapters(
                            [(title, files) for _, title, files in chapter_groups],
                            full_path,
                            bitrate=args.bitrate,
                        )
                        print(f"  Full book: {n_chunks} chunk(s), {n_chapters} chapter marker(s) -> {full_path}")
                        produced_finals.append(full_path)
                    except Exception as exc:
                        print(f"  Full audiobook concat failed: {exc}")

                # 3) Optional speed-adjusted copies of every final file (pitch preserved).
                if speed_factor and speed_factor != 1.0:
                    from audio_speed import change_speed

                    print(f"Applying speed {speed_factor:g}x to {len(produced_finals)} file(s) (pitch preserved)...")
                    for path in produced_finals:
                        try:
                            slowed = change_speed(path, speed_factor, bitrate=args.bitrate)
                            print(f"  {slowed}")
                        except Exception as exc:
                            print(f"  speed change failed for {path}: {exc}")
        finally:
            print("=" * 60)
            print("TOTAL SUMMARY")
            print(f"Total audio generated: {total_audio_seconds:.2f} seconds")
            print(f"Total processing time: {total_processing_seconds:.2f} seconds")

            avg_rtf = total_processing_seconds / total_audio_seconds if total_audio_seconds > 0 else 0.0
            avg_inv_rtf = total_audio_seconds / total_processing_seconds if total_processing_seconds > 0 else 0.0
            print(f"Average RTF (processing/audio): {avg_rtf:.3f}")
            print(f"Average 1/RTF (audio/processing): {avg_inv_rtf:.3f}x")
            print("=" * 60)
            sys.stdout = original_stdout

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
