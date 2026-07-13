#!/usr/bin/env python3
"""
Create a reusable voice profile from a natural-language description.

Voice *design* (Qwen3-TTS-12Hz-1.7B-VoiceDesign) turns a text description into a
brand-new voice. Because each design call is stochastic, we design the voice
ONCE here, capture the sample audio, and save it as a standard reference profile:

    ref/<voice_name>/
    ├── ref_audio.wav     # the designed voice sample
    ├── ref_text.txt      # exact transcript of ref_audio.wav (the seed sentence)
    └── description.txt    # the instruct description used to design the voice

That profile then plugs straight into the existing voice-CLONING batch pipeline
(client_batch_from_text.py / client_batch_from_book.py), which reuses the fixed
sample so the narrator's voice stays consistent across an entire book.

Usage:
    python client/create_voice.py --name grandpa_joe \
        --instruct "A warm, elderly American man with a gentle, unhurried storytelling voice."

    # override the seed sentence that gets synthesized (becomes ref_text.txt):
    python client/create_voice.py --name news_anchor \
        --instruct "A crisp, confident female news anchor, neutral American accent." \
        --text "Good evening. Here are tonight's top stories from around the world."

    # read the description from a file instead:
    python client/create_voice.py --name villain --instruct-file ref_prompts/villain.txt
"""

import argparse
import base64
import sys
from pathlib import Path

import requests

from utils import load_env, read_text_file

# A phonetically varied default seed. Kept short (~6-8s of speech) so it makes a
# clean reference clip for cloning, but rich enough to capture the timbre.
DEFAULT_SEED_TEXT = (
    "The morning sun rose gently over the quiet valley, and a soft breeze "
    "carried the sound of distant church bells across the fields."
)


def design_voice(endpoint_url: str, payload: dict) -> dict:
    response = requests.post(
        endpoint_url,
        json=payload,
        timeout=900,
        headers={"Content-Type": "application/json"},
    )
    response.raise_for_status()
    return response.json()


def main() -> int:
    env = load_env()

    parser = argparse.ArgumentParser(description="Design a reusable voice profile from a text description")
    parser.add_argument("--name", required=True, help="Voice/narrator name → saved as ref/<name>/")
    parser.add_argument("--instruct", help="Natural-language description of the desired voice")
    parser.add_argument("--instruct-file", help="Read the voice description from a text file")
    parser.add_argument("--text", help="Seed sentence to synthesize (becomes ref_text.txt)")
    parser.add_argument("--text-file", help="Read the seed sentence from a text file")
    parser.add_argument("--language", default="English", help="Language (default: English)")
    parser.add_argument("--endpoint", help="Design endpoint URL (overrides DESIGN_ENDPOINT_URL)")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--force", action="store_true", help="Overwrite an existing ref/<name>/ profile")
    args = parser.parse_args()

    # Resolve the voice description
    if args.instruct_file:
        instruct = read_text_file(args.instruct_file)
    elif args.instruct:
        instruct = args.instruct.strip()
    else:
        print("ERROR: provide a voice description via --instruct or --instruct-file")
        return 1
    if not instruct:
        print("ERROR: voice description is empty")
        return 1

    # Resolve the seed text
    if args.text_file:
        seed_text = read_text_file(args.text_file)
    elif args.text:
        seed_text = args.text.strip()
    else:
        seed_text = DEFAULT_SEED_TEXT

    endpoint_url = args.endpoint or env.get("DESIGN_ENDPOINT_URL")
    if not endpoint_url:
        print("ERROR: no design endpoint. Set DESIGN_ENDPOINT_URL in .env or pass --endpoint")
        return 1

    ref_dir = Path("ref") / args.name
    ref_audio_path = ref_dir / "ref_audio.wav"
    if ref_audio_path.exists() and not args.force:
        print(f"ERROR: {ref_audio_path} already exists. Use --force to overwrite.")
        return 1

    print("=" * 60)
    print("Qwen3 TTS Voice Design → reference profile")
    print("=" * 60)
    print(f"Voice name : {args.name}")
    print(f"Endpoint   : {endpoint_url}")
    print(f"Language   : {args.language}")
    print(f"Description: {instruct}")
    print(f"Seed text  : {seed_text}")
    print()

    payload = {
        "text": seed_text,
        "instruct": instruct,
        "language": args.language,
        "max_new_tokens": args.max_new_tokens,
    }

    print("Designing voice (this wakes the Modal container on cold start)...")
    try:
        result = design_voice(endpoint_url, payload)
    except requests.RequestException as exc:
        print(f"ERROR: request failed: {exc}")
        return 1

    if not result.get("success", False):
        print(f"ERROR: server processing failed: {result.get('error', 'Unknown error')}")
        return 1

    audio_b64 = result.get("audio_base64")
    if not audio_b64:
        print("ERROR: no audio returned from the design endpoint")
        return 1

    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_audio_path.write_bytes(base64.b64decode(audio_b64))
    (ref_dir / "ref_text.txt").write_text(seed_text + "\n")
    (ref_dir / "description.txt").write_text(instruct + "\n")

    duration = result.get("duration_seconds", 0.0)
    print()
    print("=" * 60)
    print("SUCCESS — voice profile created")
    print(f"  {ref_audio_path}  ({duration:.2f}s @ {result.get('sample_rate')} Hz)")
    print(f"  {ref_dir / 'ref_text.txt'}")
    print(f"  {ref_dir / 'description.txt'}")
    print("=" * 60)
    print()
    print("Next: narrate a text file with this voice via the cloning pipeline:")
    print(f"  python client/client_batch_from_text.py --input input/txt/yourfile.txt --narrator {args.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
