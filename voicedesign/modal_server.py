"""
Qwen3 TTS Voice Design Server on Modal

This module provides a voice *design* service using the
Qwen3-TTS-12Hz-1.7B-VoiceDesign model. Unlike the Base model (voice cloning
from reference audio), the VoiceDesign model synthesizes a brand-new voice from
a natural-language description (the ``instruct`` string).

It's designed to:
- Run on Modal cloud with GPU acceleration
- Use the shared Modal Volume for persistent model storage (same as TTS/ASR)
- Limit to max 1 instance for cost control
- Scale to zero when idle

Web endpoint budget note (Starter plan = 8 deployed endpoints): this app uses 2
(``generate`` + ``settings``), matching the TTS card app pattern.
"""

import modal
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from voice_design_core import VoiceDesignerCore, MODEL_ID, ATTN_IMPLEMENTATION

FLASH_ATTN_WHEEL_URL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
    "flash_attn-2.8.3%2Bcu12torch2.8cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
)
SCALEDOWN_WINDOW = 300  # 5 minutes scaledown window to keep container warm after last request
TIMEOUT = 1200
MEMORY = 16384

# Image with all dependencies pre-installed
IMAGE_BASE = "nvidia/cuda:12.8.0-devel-ubuntu22.04"
GPU_TYPE = "A10"
IMAGE_ENV = {
    "CUDA_HOME": "/usr/local/cuda",
    "HF_HOME": "/models/hf_cache",
    "TRANSFORMERS_CACHE": "/models/transformers_cache",
    "HF_HUB_CACHE": "/models/hf_hub_cache",
    "PYTHONUNBUFFERED": "1",
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "ENABLE_DEBUG_TIMINGS": "0",
}

CORE_FILE = PROJECT_ROOT / "voice_design_core.py"

image = (
    modal.Image.from_registry(
        IMAGE_BASE,
        add_python="3.11",
    )
    .entrypoint([])  # optional: silence base image entrypoint noise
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
    .pip_install(
        "qwen-tts>=0.0.5",
        extra_options="--no-deps",
    )
    .pip_install(
        "transformers==4.57.3",
        "accelerate>=0.25.0",
        "soundfile>=0.12.1",
        "librosa>=0.10.2",
        "numpy>=1.24.0",
        "onnxruntime>=1.18.0",
        "sox>=1.4.1",
        "fastapi[standard]>=0.110.0",
        "pydantic>=2.0.0",
    )
    .pip_install("torch==2.8.0")
    .pip_install("torchaudio==2.8.0")
    .run_commands(f"python -m pip install --no-cache-dir '{FLASH_ATTN_WHEEL_URL}'")
    .env(IMAGE_ENV)
    .add_local_file(str(CORE_FILE), remote_path="/root/voice_design_core.py")
)

# App definition
app = modal.App(f"qwen3-tts-voice-design-{GPU_TYPE}", image=image)

# Shared volume for model persistence (same Volume as TTS/ASR)
volume = modal.Volume.from_name("qwen3-tts-models", create_if_missing=True)
MODEL_DIR = "/models"


@app.cls(
    gpu=GPU_TYPE,
    max_containers=1,  # HARD LIMIT: Never exceed 1 instance
    min_containers=0,  # Scale to zero when idle (no charges)
    scaledown_window=SCALEDOWN_WINDOW,
    volumes={MODEL_DIR: volume},
    enable_memory_snapshot=True,  # Fast cold starts by restoring memory state
    timeout=TIMEOUT,
    memory=MEMORY,
)
class Qwen3VoiceDesigner:
    """
    Voice design service using Qwen3 TTS 1.7B VoiceDesign model.

    Usage:
        1. Deploy: modal deploy voicedesign/modal_server.py
        2. Get endpoint URL from deployment output
        3. Send POST request with text + instruct (natural-language voice description)
    """

    @modal.enter()
    def load_model(self):
        """Load model once when container starts (cold start only)."""
        print("=" * 60)
        print("Initializing Qwen3 TTS Voice Designer...")
        print("=" * 60)
        model_path = f"{MODEL_DIR}/{MODEL_ID}"
        self.core = VoiceDesignerCore(
            model_path=model_path,
            model_id=MODEL_ID,
            attn_implementation=ATTN_IMPLEMENTATION,
        )
        self.core.load_model()

    @modal.method()
    def design_voice(
        self,
        text,
        instruct: str,
        language: str = "Auto",
        max_new_tokens: int = 2048,
    ) -> dict:
        """
        Design a new voice from a description and generate speech.

        Args:
            text: Text to synthesize (string or list of strings)
            instruct: Natural-language description of the desired voice
            language: Language (default: "Auto")
            max_new_tokens: Hard cap on generated tokens

        Returns:
            Dict with audio_base64 (single) or audio_base64s (batch), sample_rate,
            duration_seconds, etc.
        """
        return self.core.design_voice(
            text=text,
            instruct=instruct,
            language=language,
            max_new_tokens=max_new_tokens,
        )

    @modal.fastapi_endpoint(method="POST")
    def generate(self, request: dict) -> dict:
        """
        FastAPI endpoint for HTTP access.

        Example request:
        {
            "text": "Hello, this is a freshly designed voice.",
            "instruct": "A warm, middle-aged British man with a calm, measured pace.",
            "language": "English"  // optional, default: "Auto"
        }
        """
        return self.design_voice.local(
            text=request.get("text", ""),
            instruct=request.get("instruct", ""),
            language=request.get("language", "Auto"),
            max_new_tokens=request.get("max_new_tokens", 2048),
        )

    @modal.fastapi_endpoint(method="GET")
    def settings(self) -> dict:
        """Runtime settings snapshot."""
        import platform
        import torch
        from importlib import metadata

        def package_version(name: str) -> str:
            try:
                return metadata.version(name)
            except metadata.PackageNotFoundError:
                return "not-installed"

        return {
            "scaledown_window": SCALEDOWN_WINDOW,
            "timeout": TIMEOUT,
            "memory": MEMORY,
            "model_path": getattr(getattr(self, "core", None), "model_path", None),
            "attn_implementation": ATTN_IMPLEMENTATION,
            "gpu_type": GPU_TYPE,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "image_base": IMAGE_BASE,
            "image_env": IMAGE_ENV,
            "versions": {
                "python": platform.python_version(),
                "torch": package_version("torch"),
                "transformers": package_version("transformers"),
                "numpy": package_version("numpy"),
                "torchaudio": package_version("torchaudio"),
                "qwen-tts": package_version("qwen-tts"),
            },
        }


# Local testing entrypoint
@app.local_entrypoint()
def main(
    test_text: str = "Hello, this is a freshly designed voice speaking.",
    instruct: str = "A warm, middle-aged British man with a calm, measured pace.",
    language: str = "English",
):
    """
    Test the voice design service.

    Usage:
        modal run voicedesign/modal_server.py --test-text "Your text" --instruct "A deep calm voice"
    """
    import base64
    from pathlib import Path

    print("\n" + "=" * 60)
    print("LOCAL TEST: Qwen3 TTS Voice Designer")
    print("=" * 60 + "\n")
    print(f"Instruct: {instruct}")
    print(f"Text to synthesize: {test_text}\n")

    print("Calling Modal function...")
    designer = Qwen3VoiceDesigner()
    result = designer.design_voice.remote(
        text=test_text,
        instruct=instruct,
        language=language,
    )

    if result.get("success"):
        output_path = Path("output_design.wav")
        audio_data = base64.b64decode(result["audio_base64"])
        with open(output_path, "wb") as f:
            f.write(audio_data)

        print("\n" + "=" * 60)
        print("SUCCESS!")
        print(f"Generated audio: {result['duration_seconds']:.2f}s")
        print(f"Sample rate: {result['sample_rate']} Hz")
        print(f"Saved to: {output_path.absolute()}")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print(f"FAILED: {result.get('error', 'Unknown error')}")
        print("=" * 60)
