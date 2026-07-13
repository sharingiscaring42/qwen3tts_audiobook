"""
Qwen3 ASR (speech-to-text) Server on Modal

Transcription service using the Qwen3-ASR-1.7B model via the official
`qwen-asr` library (same family as the `qwen-tts` library used for TTS).

Designed to:
- Run on Modal cloud with GPU acceleration
- Reuse the existing "qwen3-tts-models" Modal Volume for weights
- Limit to max 1 GPU instance for cost control, scale to zero when idle
- Expose ONE web endpoint total (a single asgi_app with all routes inside),
  since the Modal Starter plan caps deployed web endpoints at 8.

Routes (all under the single endpoint URL):
    POST /transcribe       - synchronous transcription (short files, < ~2 min audio)
    POST /jobs             - submit async job (30-60+ min files / many files)
    GET  /jobs/{job_id}    - poll job status / fetch result
    GET  /settings         - static config (add ?gpu=1 to probe the GPU container)
    GET  /health           - liveness check (does not wake the GPU)

Deploy:
    modal run asr/download_model.py     # one-time model download
    modal deploy asr/modal_asr_server.py
"""

import modal
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from asr_core import (
    ASRCore,
    ATTN_IMPLEMENTATION,
    DEFAULT_BATCH_SIZE,
    DEFAULT_CHUNK_SECONDS,
    DEFAULT_MAX_NEW_TOKENS,
    MODEL_ID,
)

FLASH_ATTN_WHEEL_URL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
    "flash_attn-2.8.3%2Bcu12torch2.8cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
)
SCALEDOWN_WINDOW = 300  # keep GPU container warm 5 minutes after last request
TIMEOUT = 2400  # 40 min per job: covers many hours of audio at >10x realtime
MEMORY = 16384

import os

IMAGE_BASE = "nvidia/cuda:12.8.0-devel-ubuntu22.04"
# Override for benchmarking with `ASR_GPU=L4 modal run ...` (ephemeral apps
# don't consume deployed-web-endpoint slots). The deployed app stays A10.
GPU_TYPE = os.environ.get("ASR_GPU", "A10")
IMAGE_ENV = {
    "CUDA_HOME": "/usr/local/cuda",
    "HF_HOME": "/models/hf_cache",
    "TRANSFORMERS_CACHE": "/models/transformers_cache",
    "HF_HUB_CACHE": "/models/hf_hub_cache",
    "PYTHONUNBUFFERED": "1",
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}

CORE_FILE = PROJECT_ROOT / "asr_core.py"

image = (
    modal.Image.from_registry(
        IMAGE_BASE,
        add_python="3.11",
    )
    .entrypoint([])
    .apt_install(
        "ffmpeg",
        "libsndfile1",
        "git",
        "sox",
        "libsox-fmt-all",
        "build-essential",
        "ninja-build",
        "cmake",
    )
    .pip_install("packaging", "setuptools", "wheel")
    .pip_install("torch==2.8.0")
    .pip_install("qwen-asr==0.0.6")  # pins transformers 4.57.6 + accelerate 1.12
    .pip_install("fastapi[standard]>=0.110.0", "pydantic>=2.0.0")
    .run_commands(f"python -m pip install --no-cache-dir '{FLASH_ATTN_WHEEL_URL}'")
    .env(IMAGE_ENV)
    .add_local_file(str(CORE_FILE), remote_path="/root/asr_core.py")
)

# Slim CPU image for the web API container (no torch, fast cold start).
# asr_core.py is needed here too: this module imports it at module level
# (only its stdlib-level constants are used in the web container).
web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("fastapi[standard]>=0.110.0")
    .add_local_file(str(CORE_FILE), remote_path="/root/asr_core.py")
)

app = modal.App(f"qwen3-asr-{GPU_TYPE}", image=image)

# Reuse the TTS volume so both model families live on one volume
volume = modal.Volume.from_name("qwen3-tts-models", create_if_missing=True)
MODEL_DIR = "/models"


def parse_transcribe_request(request: dict) -> dict:
    """Normalize an HTTP request body into ASRCore.transcribe kwargs."""
    audios = request.get("audios_base64")
    if audios is None:
        audios = request.get("audio_base64", "")
    return {
        "audios_base64": audios,
        "language": request.get("language", "Auto"),
        "chunk_seconds": request.get("chunk_seconds", DEFAULT_CHUNK_SECONDS),
        "batch_size": request.get("batch_size", DEFAULT_BATCH_SIZE),
        "max_new_tokens": request.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS),
        "context": request.get("context", ""),
    }


@app.cls(
    gpu=GPU_TYPE,
    max_containers=1,  # HARD LIMIT: Never exceed 1 instance
    min_containers=0,  # Scale to zero when idle (no charges)
    scaledown_window=SCALEDOWN_WINDOW,
    volumes={MODEL_DIR: volume},
    enable_memory_snapshot=True,  # Fast cold starts
    timeout=TIMEOUT,
    memory=MEMORY,
)
class Qwen3ASR:
    """Qwen3-ASR-1.7B transcription service (GPU worker, no web endpoints)."""

    @modal.enter()
    def load_model(self):
        model_path = f"{MODEL_DIR}/{MODEL_ID}"
        self.core = ASRCore(
            model_path=model_path,
            model_id=MODEL_ID,
            attn_implementation=ATTN_IMPLEMENTATION,
        )
        self.core.load_model()

    @modal.method()
    def transcribe(
        self,
        audios_base64,
        language: str = "Auto",
        chunk_seconds: int = DEFAULT_CHUNK_SECONDS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        context: str = "",
    ) -> dict:
        """Transcribe one or many base64 audio payloads. Long files are
        chunked at low-energy boundaries and batched on the GPU."""
        return self.core.transcribe(
            audios_base64=audios_base64,
            language=language,
            chunk_seconds=chunk_seconds,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            context=context,
        )

    @modal.method()
    def get_settings(self) -> dict:
        """Runtime settings snapshot from inside the GPU container."""
        import platform
        import torch
        from importlib import metadata

        def package_version(name: str) -> str:
            try:
                return metadata.version(name)
            except metadata.PackageNotFoundError:
                return "not-installed"

        return {
            "model_path": getattr(getattr(self, "core", None), "model_path", None),
            "attn_implementation": ATTN_IMPLEMENTATION,
            "gpu_type": GPU_TYPE,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "model_load_seconds": getattr(getattr(self, "core", None), "model_load_seconds", None),
            "versions": {
                "python": platform.python_version(),
                "torch": package_version("torch"),
                "transformers": package_version("transformers"),
                "qwen-asr": package_version("qwen-asr"),
                "flash-attn": package_version("flash-attn"),
            },
        }


@app.function(
    image=web_image,
    min_containers=0,
    scaledown_window=120,
    timeout=600,
)
@modal.asgi_app()
def api():
    """Single web endpoint: FastAPI app with all ASR routes inside."""
    from fastapi import FastAPI, HTTPException

    web = FastAPI(title=f"Qwen3 ASR ({GPU_TYPE})")
    worker = Qwen3ASR()

    @web.post("/transcribe")
    def transcribe(request: dict) -> dict:
        """Synchronous transcription. Fine for short audio; for 30-60 min
        files use POST /jobs + GET /jobs/{id} to avoid HTTP timeouts."""
        return worker.transcribe.remote(**parse_transcribe_request(request))

    @web.post("/jobs")
    def submit_job(request: dict) -> dict:
        """Submit an async transcription job. Returns a job_id to poll."""
        call = worker.transcribe.spawn(**parse_transcribe_request(request))
        return {"job_id": call.object_id, "poll": f"/jobs/{call.object_id}", "success": True}

    @web.get("/jobs/{job_id}")
    def poll_job(job_id: str) -> dict:
        """Poll a job: {"status": "pending" | "done" | "error", ...}."""
        try:
            call = modal.FunctionCall.from_id(job_id)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"Unknown job_id: {exc}")
        try:
            result = call.get(timeout=0)
            return {"status": "done", "result": result}
        except TimeoutError:
            return {"status": "pending"}
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    @web.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @web.get("/settings")
    def settings(gpu: int = 0) -> dict:
        """Static config. Pass ?gpu=1 to probe the GPU container
        (starts it if cold - costs money)."""
        info = {
            "app": f"qwen3-asr-{GPU_TYPE}",
            "model_id": MODEL_ID,
            "gpu_type": GPU_TYPE,
            "attn_implementation": ATTN_IMPLEMENTATION,
            "scaledown_window": SCALEDOWN_WINDOW,
            "timeout": TIMEOUT,
            "memory": MEMORY,
            "defaults": {
                "chunk_seconds": DEFAULT_CHUNK_SECONDS,
                "batch_size": DEFAULT_BATCH_SIZE,
                "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
            },
        }
        if gpu:
            info["gpu_runtime"] = worker.get_settings.remote()
        return info

    return web


# Benchmark entrypoint: sweep batch sizes on one warm container.
# Usage:
#   modal run asr/modal_asr_server.py::bench --audio-path talk.webm --batch-sizes 8,16,24
#   ASR_GPU=L4 modal run asr/modal_asr_server.py::bench --audio-path talk.webm --batch-sizes 16
@app.local_entrypoint()
def bench(
    audio_path: str,
    configs: str = "120:8,120:16,60:16,60:32",  # chunk_seconds:batch_size pairs
    language: str = "Auto",
):
    from asr_client import prepare_audio_b64

    b64, info = prepare_audio_b64(audio_path, compress=True)
    print(f"Prepared: {info}")

    worker = Qwen3ASR()
    rows = []
    for pair in configs.split(","):
        cs, bs = (int(x) for x in pair.split(":"))
        result = worker.transcribe.remote(
            audios_base64=b64,
            language=language,
            chunk_seconds=cs,
            batch_size=bs,
        )
        if not result.get("success"):
            rows.append((cs, bs, None, None, result.get("error", "?")[:60]))
            continue
        audio_s = result["total_audio_seconds"]
        proc_s = result["processing_seconds"]
        rows.append((cs, bs, proc_s, audio_s / proc_s, ""))
        print(f"chunk={cs}s batch={bs}: {proc_s:.1f}s for {audio_s / 60:.1f} min "
              f"-> {audio_s / proc_s:.1f}x realtime")

    print("\n" + "=" * 60)
    print(f"GPU={GPU_TYPE} language={language}")
    print(f"{'chunk_s':>8} | {'batch':>6} | {'proc_s':>8} | {'x realtime':>10} | error")
    for cs, bs, proc, speed, err in rows:
        proc_txt = f"{proc:.1f}" if proc else "-"
        speed_txt = f"{speed:.1f}" if speed else "-"
        print(f"{cs:>8} | {bs:>6} | {proc_txt:>8} | {speed_txt:>10} | {err}")
    print("=" * 60)


# Local testing entrypoint
@app.local_entrypoint()
def main(
    audio_path: str = "input/test_audio.mp3",
    language: str = "Auto",
    output_path: str = "output/asr/modal_run_transcript.txt",
):
    """
    Test transcription without deploying the web endpoint.

    Usage:
        modal run asr/modal_asr_server.py --audio-path path/to/audio.mp3
    """
    import base64

    src = Path(audio_path)
    if not src.exists():
        print(f"ERROR: Audio file not found: {src}")
        return

    audio_base64 = base64.b64encode(src.read_bytes()).decode("utf-8")
    print(f"Loaded audio: {src} ({src.stat().st_size / 1024 / 1024:.1f} MB)")

    worker = Qwen3ASR()
    result = worker.transcribe.remote(audios_base64=audio_base64, language=language)

    if result.get("success"):
        text = result.get("text", "")
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print("\n" + "=" * 60)
        print("SUCCESS!")
        print(f"Language: {result.get('language')}")
        print(f"Audio: {result['total_audio_seconds'] / 60:.1f} min")
        print(f"Processing: {result['processing_seconds']:.1f}s")
        print(f"Transcript saved to: {out.absolute()}")
        print("=" * 60)
        preview = text[:400]
        print(f"\n{preview}{'...' if len(text) > 400 else ''}")
    else:
        print("\n" + "=" * 60)
        print(f"FAILED: {result.get('error', 'Unknown error')}")
        print("=" * 60)
