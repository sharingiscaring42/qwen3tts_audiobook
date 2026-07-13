"""
Shared core logic for Qwen3 TTS voice design.

Voice design generates a brand-new voice from a natural-language *description*
(the ``instruct`` string) rather than cloning a reference clip. This module is
the single source of truth for design inference, mirroring
``server/voice_cloner_core.py`` so the Modal server and any local server stay in
sync.

Note on consistency: each design call is stochastic — the same ``instruct`` can
yield a slightly different voice on each call. For long, multi-chunk narration
(audiobooks) you should design a voice ONCE, capture the sample, and then reuse
that sample as a reference for voice *cloning* (see ``client/create_voice.py``).
"""

from __future__ import annotations

import base64
import io
import os
import time
from typing import Any


MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
ATTN_IMPLEMENTATION = "kernels-community/flash-attn3"


class VoiceDesignerCore:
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
        import importlib
        from qwen_tts import Qwen3TTSModel
        from transformers.utils.import_utils import is_flash_attn_2_available

        print("=" * 60)
        print("Initializing Qwen3 TTS Voice Designer...")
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

        try:
            print("Loading model weights...")

            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda":
                print(f"GPU available: {torch.cuda.get_device_name(0)}")
                print(
                    f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
                )

            load_start = time.monotonic()
            load_kwargs = {
                "device_map": "cuda" if device == "cuda" else None,
                "dtype": torch.bfloat16 if device == "cuda" else None,
            }

            if device == "cuda" and self.attn_implementation:
                load_kwargs["attn_implementation"] = self.attn_implementation

            try:
                self.model = Qwen3TTSModel.from_pretrained(
                    model_path,
                    **{k: v for k, v in load_kwargs.items() if v is not None},
                )
            except Exception:
                if device == "cuda" and load_kwargs.get("attn_implementation"):
                    print(
                        "WARNING: flash-attn3 not available, retrying without custom attention impl."
                    )
                    load_kwargs.pop("attn_implementation", None)
                    self.model = Qwen3TTSModel.from_pretrained(
                        model_path,
                        **{k: v for k, v in load_kwargs.items() if v is not None},
                    )
                else:
                    raise

            print("torch:", torch.__version__)
            print("transformers:", __import__("transformers").__version__)
            print("transformers.flash_attn_2_available:", is_flash_attn_2_available())
            try:
                fa = importlib.import_module("flash_attn")
                print("flash_attn:", getattr(fa, "__version__", "unknown"))
            except Exception as exc:
                print("flash_attn: NOT AVAILABLE", repr(exc))

            print("requested_attn_implementation:", load_kwargs.get("attn_implementation"))

            self.model_load_seconds = time.monotonic() - load_start
            self.model_loaded_at = time.time()

            print("Model loaded successfully!")
            print("=" * 60)

        except Exception as exc:
            print(f"ERROR loading model: {exc}")
            raise

    def design_voice(
        self,
        text,
        instruct: str,
        language: str = "Auto",
        max_new_tokens: int = 2048,
    ) -> dict:
        """Generate speech in a brand-new voice described by ``instruct``.

        ``text`` may be a single string or a list of strings (batch). The same
        ``instruct`` and ``language`` are broadcast across every item in a batch
        so the whole batch shares one designed voice persona.
        """
        import torch
        import soundfile as sf

        if self.model is None:
            raise RuntimeError("Model not loaded")

        model = self.model

        print(f"\n{'='*60}")
        print("Processing voice design request...")
        if isinstance(text, list):
            text_lengths = [len(item) for item in text]
            print(f"Text list items: {len(text)}")
            print(f"Text lengths: {text_lengths}")
            print(f"Text total chars: {sum(text_lengths)}")
        else:
            print(f"Text chars: {len(text)}")
            print(f"Text: {text[:60]}{'...' if len(text) > 60 else ''}")
        print(f"Language: {language}")
        print(f"Instruct: {instruct[:80]}{'...' if len(instruct) > 80 else ''}")
        print(f"{'='*60}\n")

        request_start = time.monotonic()
        debug_timings = os.getenv("ENABLE_DEBUG_TIMINGS", "0") == "1"

        try:
            print("Generating speech from voice description...")
            processing_start = time.monotonic()
            with torch.no_grad():
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                if isinstance(text, list):
                    n = len(text)
                    language_batch = [language] * n if isinstance(language, str) else language
                    instruct_batch = [instruct] * n if isinstance(instruct, str) else instruct
                    wavs, sr = model.generate_voice_design(
                        text=text,
                        language=language_batch,
                        instruct=instruct_batch,
                        max_new_tokens=max_new_tokens,
                    )
                else:
                    wavs, sr = model.generate_voice_design(
                        text=text,
                        language=language,
                        instruct=instruct,
                        max_new_tokens=max_new_tokens,
                    )

                sample_rate_out = sr
                if sample_rate_out is None:
                    raise RuntimeError("Failed to determine sample rate for output")
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

            processing_seconds = time.monotonic() - processing_start

            print("Encoding output audio...")
            encode_start = time.monotonic()
            if isinstance(text, list):
                audio_base64s = []
                durations = []
                for wav in wavs:
                    output_buffer = io.BytesIO()
                    sf.write(output_buffer, wav, sample_rate_out, format="WAV")
                    output_buffer.seek(0)
                    audio_base64s.append(base64.b64encode(output_buffer.read()).decode("utf-8"))
                    durations.append(len(wav) / sample_rate_out)

                result = {
                    "audio_base64s": audio_base64s,
                    "sample_rate": sample_rate_out,
                    "duration_seconds": durations,
                    "text": text,
                    "language": language,
                    "instruct": instruct,
                    "success": True,
                    "processing_seconds": processing_seconds,
                    "model_load_seconds": self.model_load_seconds,
                    "model_loaded_at": self.model_loaded_at,
                }
            else:
                generated_audio = wavs[0]
                output_buffer = io.BytesIO()
                sf.write(output_buffer, generated_audio, sample_rate_out, format="WAV")
                output_buffer.seek(0)
                output_base64 = base64.b64encode(output_buffer.read()).decode("utf-8")

                result = {
                    "audio_base64": output_base64,
                    "sample_rate": sample_rate_out,
                    "duration_seconds": len(generated_audio) / sample_rate_out,
                    "text": text,
                    "language": language,
                    "instruct": instruct,
                    "success": True,
                    "processing_seconds": processing_seconds,
                    "model_load_seconds": self.model_load_seconds,
                    "model_loaded_at": self.model_loaded_at,
                }

            encode_seconds = time.monotonic() - encode_start

            if debug_timings:
                gpu_mem = None
                if torch.cuda.is_available():
                    gpu_mem = {
                        "allocated_gb": torch.cuda.memory_allocated() / 1024**3,
                        "reserved_gb": torch.cuda.memory_reserved() / 1024**3,
                    }
                result["timing_breakdown"] = {
                    "generate_seconds": processing_seconds,
                    "encode_seconds": encode_seconds,
                }
                result["gpu_memory"] = gpu_mem

            print(f"\n{'='*60}")
            print("Request completed successfully!")
            if isinstance(result.get("duration_seconds"), list):
                total_audio = sum(result["duration_seconds"])
                print(f"Generated: {total_audio:.2f}s of audio (batch)")
            else:
                total_audio = result["duration_seconds"]
                print(f"Generated: {total_audio:.2f}s of audio")
            if processing_seconds > 0:
                print(f"1/RTF (audio/processing): {total_audio / processing_seconds:.3f}x")
            print(f"{'='*60}\n")

            return result

        except Exception as exc:
            print(f"\nERROR during voice design: {exc}")
            import traceback

            traceback.print_exc()
            return {
                "audio_base64": "",
                "sample_rate": 0,
                "duration_seconds": 0.0,
                "text": text,
                "instruct": instruct,
                "success": False,
                "error": str(exc),
                "processing_seconds": time.monotonic() - request_start,
                "model_load_seconds": self.model_load_seconds,
                "model_loaded_at": self.model_loaded_at,
            }
