import argparse
import subprocess
from pathlib import Path

TRIM_TAIL_SECONDS = 0.1


def probe_duration(path: Path) -> float:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


def write_concat_list(files, list_path) -> int:
    """Write an ffmpeg concat list for *files* (ordered), trimming each tail."""
    files = list(files)
    if not files:
        raise FileNotFoundError("No WAV files found to concatenate")
    with open(list_path, "w") as f:
        for path in files:
            duration = probe_duration(Path(path))
            outpoint = max(0.0, duration - TRIM_TAIL_SECONDS)
            f.write(f"file '{Path(path).resolve()}'\n")
            f.write(f"outpoint {outpoint:.6f}\n")
    return len(files)


def _numeric_suffix(p: Path) -> int:
    """Return the trailing numeric chunk index from a filename like ``name_3.wav``."""
    last = p.stem.rsplit("_", 1)[-1]
    return int(last) if last.isdigit() else 0


def build_concat_list(input_dir: str, basename: str, output_path: str) -> int:
    d = Path(input_dir)

    # 1. Try the exact basename prefix the caller asked for.
    files = sorted(d.glob(f"{basename}_*.wav"), key=_numeric_suffix)

    # 2. Fallback: grab every WAV with a numeric _N suffix (covers mismatched
    #    basename, e.g. text file stem ≠ directory name).
    if not files:
        files = sorted(
            [p for p in d.glob("*.wav") if p.stem.rsplit("_", 1)[-1].isdigit()],
            key=_numeric_suffix,
        )
        if files:
            found_prefix = files[0].stem.rsplit("_", 1)[0]
            print(
                f"WARNING: No WAV files matching '{basename}_*.wav' in {d}\n"
                f"         Found {len(files)} WAV file(s) with prefix '{found_prefix}' — using those."
            )

    # 3. Last resort: any WAV at all (unnumbered single-chunk runs, etc.).
    if not files:
        files = sorted(d.glob("*.wav"), key=lambda p: p.name)
        if files:
            print(
                f"WARNING: No numbered WAV files in {d}\n"
                f"         Found {len(files)} WAV file(s) — concatenating in name order."
            )

    if not files:
        raise FileNotFoundError(
            f"No WAV files found in {d}\n"
            f"  Tried: '{basename}_*.wav', then '*_<N>.wav', then '*.wav'."
        )

    return write_concat_list(files, output_path)


def concat_files(files, output_path, fmt: str = "ogg", bitrate: str = "48k") -> int:
    """Fuse an explicit ordered list of WAV *files* into *output_path*."""
    files = list(files)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    concat_list = output_path.parent / f".{output_path.stem}_concat_list.txt"
    count = write_concat_list(files, concat_list)
    codec = "libopus" if fmt == "ogg" else "aac"
    command = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c:a", codec, "-b:a", bitrate, str(output_path),
    ]
    subprocess.run(command, check=True)
    return count


def concatenate(input_dir, basename: str, output_path, fmt: str = "ogg", bitrate: str = "48k") -> int:
    """Concatenate + trim + transcode the WAV chunks in *input_dir* into *output_path*.

    Reusable helper shared by this CLI and the batch text/book clients. Returns
    the number of chunks fused.
    """
    input_dir = Path(input_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    concat_list = input_dir / "concat_list.txt"
    count = build_concat_list(str(input_dir), basename, str(concat_list))
    print(f"Found {count} chunks")
    print(f"Trimming last {TRIM_TAIL_SECONDS:.3f}s of each chunk")

    codec = "libopus" if fmt == "ogg" else "aac"
    command = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c:a", codec, "-b:a", bitrate, str(output_path),
    ]
    print("Running:", " ".join(command))
    subprocess.run(command, check=True)
    return count


def _escape_ffmeta(value: str) -> str:
    out = value
    for ch in ("\\", "=", ";", "#"):
        out = out.replace(ch, "\\" + ch)
    return out.replace("\n", " ").replace("\r", " ")


def concat_with_chapters(chapter_groups, output_path, bitrate: str = "64k"):
    """Fuse ALL chunks into one file with embedded chapter markers.

    *chapter_groups* is an ordered list of ``(title, [wav_paths])``. Chapter
    start/end times are computed from the real per-chunk durations (minus the
    tail trim). Output is AAC in an ``.m4b`` container — the de-facto audiobook
    format with the most universal chapter-marker support.

    Returns ``(num_chunks_fused, num_chapters)``.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_files = []
    chapters = []  # (title, start_ms, end_ms)
    cursor_ms = 0
    for title, files in chapter_groups:
        files = [Path(f) for f in files if Path(f).exists()]
        if not files:
            continue
        start_ms = cursor_ms
        for f in files:
            eff = max(0.0, probe_duration(f) - TRIM_TAIL_SECONDS)
            cursor_ms += int(round(eff * 1000))
            all_files.append(f)
        chapters.append((title, start_ms, cursor_ms))

    if not all_files:
        raise FileNotFoundError("No WAV files found to concatenate")

    concat_list = output_path.parent / f".{output_path.stem}_concat_list.txt"
    write_concat_list(all_files, concat_list)

    meta_path = output_path.parent / f".{output_path.stem}_chapters.ffmeta"
    with open(meta_path, "w") as m:
        m.write(";FFMETADATA1\n")
        for title, start_ms, end_ms in chapters:
            m.write("[CHAPTER]\nTIMEBASE=1/1000\n")
            m.write(f"START={start_ms}\nEND={end_ms}\n")
            m.write(f"title={_escape_ffmeta(title)}\n")

    command = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-i", str(meta_path),
        "-map", "0:a", "-map_metadata", "1", "-map_chapters", "1",
        "-c:a", "aac", "-b:a", bitrate,
        str(output_path),
    ]
    subprocess.run(command, check=True)
    return len(all_files), len(chapters)


def main() -> int:
    parser = argparse.ArgumentParser(description="Concatenate WAV chunks and transcode")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--basename")
    parser.add_argument("--output")
    parser.add_argument("--bitrate", default="48k")
    parser.add_argument("--format", choices=["ogg", "m4a"], default="ogg")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    book_name = input_dir.parent.name if input_dir.name == "intermediary_audio" else input_dir.name
    basename = args.basename or book_name

    if args.output:
        output_path = Path(args.output)
    else:
        output_dir = input_dir.parent / "final_audio" if input_dir.name == "intermediary_audio" else input_dir
        output_ext = "ogg" if args.format == "ogg" else "m4a"
        output_path = output_dir / f"{basename}_full.{output_ext}"

    try:
        concatenate(input_dir, basename, output_path, fmt=args.format, bitrate=args.bitrate)
    except subprocess.CalledProcessError as exc:
        return exc.returncode or 1
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
