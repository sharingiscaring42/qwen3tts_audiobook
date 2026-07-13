"""
Shared core logic for Qwen3 ASR transcription.

This module is used by the Modal ASR server (and any future local server) so
they stay in sync. It wraps the official `qwen-asr` library (same family as
the `qwen-tts` library used for TTS).

Long-audio strategy (optimized for 30-60+ minute files):
- Each input audio is decoded, downmixed to mono and resampled to 16 kHz.
- It is then pre-split into ~CHUNK_SECONDS chunks at low-energy boundaries
  using the library's own splitter (lossless: chunks concatenate back to the
  exact original audio).
- All chunks from all files are transcribed as one flat batch
  (max_inference_batch_size controls GPU batching), then texts are
  re-assembled per file.

Smaller chunks + bigger batches beat the library's default 20-minute chunks
because decoding is autoregressive: 12 x 5-min chunks decoded in parallel
finish much faster than 3 x 20-min chunks decoded sequentially token-by-token.
"""

from __future__ import annotations

import base64
import io
import os
import subprocess
import time
from typing import Any


MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
ATTN_IMPLEMENTATION = "flash_attention_2"

DEFAULT_CHUNK_SECONDS = 300  # 5-minute chunks: good batch parallelism on A10
DEFAULT_BATCH_SIZE = 8       # chunks decoded in parallel per forward pass
DEFAULT_MAX_NEW_TOKENS = 2048  # ~5 min of dense speech is well under this

# Languages written without spaces between words: join their chunks with ""
NO_SPACE_LANGUAGES = {"Chinese", "Cantonese", "Japanese", "Thai"}


def _ffmpeg_decode_to_wav(audio_bytes: bytes) -> bytes:
    """Fallback decoder: pipe unknown container formats (m4a/mp4/webm...)
    through ffmpeg to 16 kHz mono WAV."""
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-i", "pipe:0",
        "-ac", "1",
        "-ar", "16000",
        "-f", "wav",
        "pipe:1",
    ]
    result = subprocess.run(command, input=audio_bytes, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed to decode audio: {result.stderr.decode(errors='replace').strip()}"
        )
    return result.stdout


def _decode_audio_base64(audio_base64: str):
    """Decode a base64 audio payload (wav/flac/ogg/opus/mp3, or anything
    ffmpeg can read) into a mono 16 kHz float32 waveform in [-1, 1]."""
    import numpy as np
    import soundfile as sf
    from qwen_asr.inference.utils import normalize_audio_input

    if "," in audio_base64 and audio_base64.strip().startswith("data:"):
        audio_base64 = audio_base64.split(",", 1)[1]
    audio_bytes = base64.b64decode(audio_base64)

    try:
        wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    except Exception:
        wav_bytes = _ffmpeg_decode_to_wav(audio_bytes)
        wav, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)

    return normalize_audio_input((np.asarray(wav), int(sr)))


def _join_chunk_texts(texts: list[str], languages: list[str]) -> str:
    """Join per-chunk transcripts back into one document."""
    cleaned = [t.strip() for t in texts if t and t.strip()]
    if not cleaned:
        return ""
    langs = {l for l in languages if l}
    separator = "" if langs and langs <= NO_SPACE_LANGUAGES else " "
    return separator.join(cleaned)


class ASRCore:
    def __init__(
        self,
        model_path: str | None = None,
        model_id: str = MODEL_ID,
        attn_implementation: str | None = ATTN_IMPLEMENTATION,
    ) -> None:
        self.model_id = model_id
        self.attn_implementation = attn_implementation
        self.model_path = model_path or model_id
        self.model: Any = None
        self.model_load_seconds = None
        self.model_loaded_at = None

    def load_model(self) -> None:
        import torch
        from qwen_asr import Qwen3ASRModel

        print("=" * 60)
        print("Initializing Qwen3 ASR...")
        print("=" * 60)

        model_path = self.model_path

        if model_path != self.model_id and not os.path.exists(model_path):
            print(f"WARNING: Model not found at {model_path}")
            print("Falling back to HuggingFace Hub download...")
            model_path = self.model_id
        elif model_path == self.model_id:
            print(f"Loading model from HuggingFace Hub: {model_path}")
        else:
            print(f"Loading model from local path: {model_path}")

        self.model_path = model_path

        device = "cuda" if torch.cuda.is_available() else "cpu"
        attn_implementation = self.attn_implementation
        dtype = torch.float32
        if device == "cuda":
            print(f"GPU available: {torch.cuda.get_device_name(0)}")
            print(
                f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
            )
            capability = torch.cuda.get_device_capability(0)
            if capability >= (8, 0):
                dtype = torch.bfloat16
            else:
                # Pre-Ampere (e.g. T4): no bf16, and flash-attn 2 requires Ampere+
                dtype = torch.float16
                if attn_implementation == "flash_attention_2":
                    print("Pre-Ampere GPU: using fp16 and dropping flash_attention_2.")
                    attn_implementation = None

        load_start = time.monotonic()
        load_kwargs: dict[str, Any] = {
            "dtype": dtype,
            "device_map": "cuda:0" if device == "cuda" else None,
            "max_inference_batch_size": DEFAULT_BATCH_SIZE,
            "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        }
        if device == "cuda" and attn_implementation:
            load_kwargs["attn_implementation"] = attn_implementation

        try:
            self.model = Qwen3ASRModel.from_pretrained(
                model_path,
                **{k: v for k, v in load_kwargs.items() if v is not None},
            )
        except Exception:
            if load_kwargs.get("attn_implementation"):
                print(
                    "WARNING: flash attention not available, retrying without custom attention impl."
                )
                load_kwargs.pop("attn_implementation", None)
                self.model = Qwen3ASRModel.from_pretrained(
                    model_path,
                    **{k: v for k, v in load_kwargs.items() if v is not None},
                )
            else:
                raise

        print("torch:", torch.__version__)
        print("transformers:", __import__("transformers").__version__)
        print("requested_attn_implementation:", self.attn_implementation)

        self.model_load_seconds = time.monotonic() - load_start
        self.model_loaded_at = time.time()

        print(f"Model loaded in {self.model_load_seconds:.1f}s")
        print("=" * 60)

    def transcribe(
        self,
        audios_base64,
        language: str = "Auto",
        chunk_seconds: int = DEFAULT_CHUNK_SECONDS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        context: str = "",
    ) -> dict:
        """
        Transcribe one or more base64-encoded audio files.

        Args:
            audios_base64: Base64 audio string, or list of them. Any format
                soundfile or ffmpeg can decode (wav, flac, ogg/opus, mp3, m4a...).
            language: "Auto"/""/None for detection, or a supported language name
                (e.g. "English", "French").
            chunk_seconds: Pre-split size for long audio (<= 1200).
            batch_size: Chunks transcribed in parallel per forward pass.
            max_new_tokens: Generation budget per chunk.
            context: Optional context/biasing text passed to the model.

        Returns:
            Dict with per-file "results" (text, language, audio_seconds,
            num_chunks), plus totals and timing.
        """
        from qwen_asr.inference.utils import (
            SAMPLE_RATE,
            merge_languages,
            split_audio_into_chunks,
        )

        if self.model is None:
            raise RuntimeError("Model not loaded")

        single_input = isinstance(audios_base64, str)
        audio_list = [audios_base64] if single_input else list(audios_base64)

        forced_language = None
        if language and str(language).strip().lower() not in ("", "auto"):
            forced_language = str(language).strip()

        chunk_seconds = min(int(chunk_seconds or DEFAULT_CHUNK_SECONDS), 1200)
        batch_size = int(batch_size or DEFAULT_BATCH_SIZE)
        max_new_tokens = int(max_new_tokens or DEFAULT_MAX_NEW_TOKENS)

        print(f"\n{'=' * 60}")
        print("Processing transcription request...")
        print(f"Files: {len(audio_list)}")
        print(f"Language: {language} | chunk_seconds={chunk_seconds} "
              f"batch_size={batch_size} max_new_tokens={max_new_tokens}")
        print(f"{'=' * 60}\n")

        request_start = time.monotonic()

        try:
            # 1) Decode all inputs to mono 16 kHz waveforms
            decode_start = time.monotonic()
            wavs = []
            durations = []
            for i, b64 in enumerate(audio_list):
                wav = _decode_audio_base64(b64)
                duration = len(wav) / SAMPLE_RATE
                wavs.append(wav)
                durations.append(duration)
                print(f"File {i + 1}/{len(audio_list)}: {duration / 60:.1f} min of audio")
            decode_seconds = time.monotonic() - decode_start

            # 2) Pre-split each file into chunks at low-energy boundaries
            chunk_wavs = []
            chunk_owner = []
            for i, wav in enumerate(wavs):
                parts = split_audio_into_chunks(wav, SAMPLE_RATE, max_chunk_sec=chunk_seconds)
                for chunk_wav, _offset in parts:
                    chunk_wavs.append(chunk_wav)
                    chunk_owner.append(i)
            print(f"Total chunks: {len(chunk_wavs)} (from {len(wavs)} file(s))")

            # 3) Transcribe all chunks as one flat batched call
            self.model.max_inference_batch_size = batch_size
            if self.model.backend == "transformers":
                self.model.max_new_tokens = max_new_tokens

            transcribe_start = time.monotonic()
            outputs = self.model.transcribe(
                audio=[(chunk, SAMPLE_RATE) for chunk in chunk_wavs],
                context=context or "",
                language=forced_language,
            )
            processing_seconds = time.monotonic() - transcribe_start

            # 4) Re-assemble per file
            per_file_texts: list[list[str]] = [[] for _ in wavs]
            per_file_langs: list[list[str]] = [[] for _ in wavs]
            for owner, out in zip(chunk_owner, outputs):
                per_file_texts[owner].append(out.text)
                per_file_langs[owner].append(out.language)

            results = []
            for i in range(len(wavs)):
                results.append(
                    {
                        "index": i,
                        "text": _join_chunk_texts(per_file_texts[i], per_file_langs[i]),
                        "language": merge_languages(per_file_langs[i]),
                        "audio_seconds": durations[i],
                        "num_chunks": len(per_file_texts[i]),
                    }
                )

            total_audio = sum(durations)
            result = {
                "results": results,
                "success": True,
                "total_audio_seconds": total_audio,
                "decode_seconds": decode_seconds,
                "processing_seconds": processing_seconds,
                "model_load_seconds": self.model_load_seconds,
                "model_loaded_at": self.model_loaded_at,
            }
            if single_input:
                result["text"] = results[0]["text"]
                result["language"] = results[0]["language"]

            print(f"\n{'=' * 60}")
            print("Request completed successfully!")
            print(f"Transcribed: {total_audio / 60:.1f} min of audio")
            if processing_seconds > 0:
                print(f"Speed (audio/processing): {total_audio / processing_seconds:.1f}x realtime")
            print(f"{'=' * 60}\n")

            return result

        except Exception as exc:
            print(f"\nERROR during transcription: {exc}")
            import traceback

            traceback.print_exc()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()  # release after OOM so the container stays usable
            except Exception:
                pass
            return {
                "results": [],
                "success": False,
                "error": str(exc),
                "processing_seconds": time.monotonic() - request_start,
                "model_load_seconds": self.model_load_seconds,
                "model_loaded_at": self.model_loaded_at,
            }
