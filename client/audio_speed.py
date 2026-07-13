#!/usr/bin/env python3
"""
Change the playback speed of an audio file without changing its pitch.

Uses ffmpeg's ``atempo`` filter, so slowing speech down just makes it slower and
more measured (no deep-voice / chipmunk artifact). ``atempo`` only accepts
factors in [0.5, 2.0], so larger changes are chained automatically.

Usage:
    # 80% speed (slower) — accepts 0.8 or 80%
    python client/audio_speed.py input.ogg --speed 0.8
    python client/audio_speed.py input.ogg --speed 80%

    # custom output / bitrate
    python client/audio_speed.py in.m4b --speed 0.9 --output out.m4b --bitrate 96k

Speed meaning: --speed 0.8 => plays at 80% speed (1.25x longer). 1.0 = unchanged,
2.0 = twice as fast.
"""

import argparse
import subprocess
from pathlib import Path

# ext -> encoder to re-encode with (keeps the same container/format as the input)
CODEC_BY_EXT = {
    ".ogg": "libopus",
    ".opus": "libopus",
    ".m4a": "aac",
    ".m4b": "aac",
    ".mp4": "aac",
    ".aac": "aac",
    ".mp3": "libmp3lame",
    ".wav": "pcm_s16le",
    ".flac": "flac",
}


def parse_speed(raw: str) -> float:
    raw = raw.strip()
    value = float(raw[:-1]) / 100.0 if raw.endswith("%") else float(raw)
    if value <= 0:
        raise ValueError("speed must be > 0")
    return value


def atempo_chain(factor: float) -> list[float]:
    """Decompose a tempo *factor* into a chain each within ffmpeg's [0.5, 2.0]."""
    factors: list[float] = []
    while factor < 0.5:
        factors.append(0.5)
        factor /= 0.5
    while factor > 2.0:
        factors.append(2.0)
        factor /= 2.0
    factors.append(round(factor, 6))
    return factors


def change_speed(input_path, speed: float, output_path=None, bitrate: str = "48k"):
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(input_path)

    ext = input_path.suffix.lower()
    if output_path is None:
        tag = f"{speed:g}x".replace(".", "_")
        output_path = input_path.with_name(f"{input_path.stem}_{tag}{input_path.suffix}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    filt = ",".join(f"atempo={f:g}" for f in atempo_chain(speed))

    command = ["ffmpeg", "-y", "-i", str(input_path), "-filter:a", filt]
    codec = CODEC_BY_EXT.get(ext)
    if codec:
        command += ["-c:a", codec]
        if codec != "pcm_s16le" and codec != "flac":
            command += ["-b:a", bitrate]
    command += ["-map_metadata", "0"]  # keep tags/chapters where the container supports it
    command.append(str(output_path))

    print("Filter:", filt)
    print("Running:", " ".join(command))
    subprocess.run(command, check=True)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Change audio speed without changing pitch")
    parser.add_argument("input", help="Input audio file")
    parser.add_argument("--speed", required=True, help="Target speed, e.g. 0.8 or 80%% (0.8 = slower)")
    parser.add_argument("--output", help="Output path (default: <input>_<speed>x.<ext>)")
    parser.add_argument("--bitrate", default="48k", help="Output bitrate for lossy formats (default: 48k)")
    args = parser.parse_args()

    try:
        speed = parse_speed(args.speed)
    except ValueError as exc:
        print(f"ERROR: bad --speed: {exc}")
        return 2

    out = change_speed(args.input, speed, args.output, args.bitrate)
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
