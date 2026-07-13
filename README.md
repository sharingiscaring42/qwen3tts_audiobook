# Qwen3 TTS 1.7B Voice Cloning on Modal

A production-ready voice cloning service using Qwen3-TTS 1.7B deployed on Modal's serverless cloud infrastructure.

## Install

```bash
pip install -r requirements.txt
```

Notes:
- The GPU/server dependencies are installed inside the Modal container on deploy.
- `ffmpeg` is required locally to run audio concatenation/transcode.

## Features

- **Voice Cloning**: Clone any voice with 3-10 seconds of reference audio
- **Cost-Effective**: Max 1 instance, scales to zero when idle
- **Fast Cold Starts**: Uses Modal Memory Snapshots for sub-second startup
- **Persistent Storage**: Model weights stored in Modal Volume (no re-downloads)
- **Simple API**: RESTful HTTP endpoint for easy integration

## Architecture

```
Local Client → HTTP POST → Modal Web Endpoint → GPU Container → Voice Clone
                                    ↓
                              Modal Volume (Model Storage)
```

## Quick Start

### 1. Authenticate with Modal

```bash
modal setup
# Or: python -m modal setup
```

### 2. Download Model (One-time)

```bash
# Download Qwen3 TTS 1.7B model (~3-4GB) to Modal Volume
modal run server/download_model.py
```

### 3. Deploy Server

```bash
# Deploy persistent app
modal deploy server/modal_server.py

# Note the endpoint URL from the output
```

### 3.5 Configure .env (required for clients)

After deploy, Modal prints two URLs:
- `Qwen3VoiceCloner.generate` → use this for `ENDPOINT_URL`
- `Qwen3VoiceCloner.settings` → use this for `SETTING_URL`

Create `.env` in repo root:
```bash
ENDPOINT_URL=https://your-endpoint.modal.run
SETTING_URL=https://your-endpoint.modal.run
```


### 4. Clone a Voice

**Option A: Command-line client (single request)**
```bash
python client/client.py "Hello, this is my cloned voice!" \
  -a reference_audio.wav \
  -t "This is the transcript of my reference audio"
```

**Option B: Editable client (edit in code)**
```bash
# Edit the CONFIG section in client/client_editable.py, then just run:
python client/client_editable.py
```

## Project Structure

```
.
├── server/modal_server.py          # Main Modal app with TTS service
├── server/download_model.py        # One-time model download script
├── voicedesign/modal_server.py     # Modal app: VoiceDesign (voice from a text description)
├── voicedesign/voice_design_core.py# Voice-design inference core
├── voicedesign/download_model.py   # One-time VoiceDesign model download
├── client/create_voice.py          # Design a voice → reusable ref/<name>/ profile
├── client/client.py                # CLI client (command-line arguments)
├── client/client_editable.py       # Editable client (edit in code)
├── client/client_batch_from_text.py# Batch client from text file
├── client/client_batch_from_book.py# Batch client from EPUB/PDF
├── client/book_extract.py          # EPUB/PDF extractor + summary
├── client/book_audio_concat.py     # Concatenate/transcode audio chunks
├── input/                          # Text inputs
├── ref/                            # Reference audio + transcript
├── output/                         # Generated audio outputs
├── result/                         # Run logs/settings snapshots
├── book_extracts/                  # Optional extract output folder
└── PROJECT_PLAN.md                 # Detailed architecture and planning
```

## Configuration

### Cost Control (Max 1 Instance)

The server is configured with strict limits to control costs (current defaults in `server/modal_server.py`):

```python
@app.cls(
    gpu="A10",             # 24GB VRAM
    max_containers=1,      # NEVER more than 1 instance
    min_containers=0,      # Scale to zero when idle
    scaledown_window=300,  # 5m grace period
    enable_memory_snapshot=True,  # Fast cold starts
)
```

### GPU Options

- **A10**: 24GB VRAM, ~$1.10/hour - current config
- **T4**: 16GB VRAM, ~$0.59/hour - lower cost
- **A100-40GB**: 40GB VRAM, ~$2.20/hour - more headroom

Edit `server/modal_server.py` to change GPU type.

## Usage Examples

### Python Client

```python
from client import clone_voice

result = clone_voice(
    text="Hello world!",
    reference_audio_path="my_voice.wav",
    reference_text="This is my voice speaking.",
    endpoint_url="https://your-endpoint.modal.run",
    output_path="output.wav"
)
```

### cURL / HTTP

```bash
curl -X POST https://your-endpoint.modal.run \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Hello world!",
    "reference_audio_base64": "<base64-encoded-audio>",
    "reference_text": "Reference audio transcript."
  }'
```

### Health Check

```bash
python client/client.py --health -e https://your-endpoint.modal.run

# Or with curl:
curl https://your-endpoint.modal.run/health
```

### Book Extraction + Summary (EPUB/PDF)

```bash
# Summary only (quick overview)
python client/book_extract.py --input "path/to/book.epub" --summary-only

# Full extract + summary
python client/book_extract.py --input "path/to/book.pdf"

# Custom output directory
python client/book_extract.py --input "book.epub" --output-dir "output/book"
```

### Batch Voice Clone from EPUB/PDF

```bash
python client/client_batch_from_book.py --input "path/to/book.epub" --start-chapter 1 --end-chapter 5
```

### One-command generate → fuse → (optional) speed

Both batch clients can run the whole pipeline in a single command:

```bash
# Text: generate chunks, fuse into one file, and emit an 80%-speed copy
python client/client_batch_from_text.py \
  --input input/txt/story.txt --narrator grandpa_joe \
  --concat --speed 0.8
# → output/text/story__grandpa_joe/final_audio/story_full.ogg (+ story_full_0_8x.ogg)

# Book: per-chapter files + a full .m4b with embedded chapter markers
python client/client_batch_from_book.py \
  --input book.epub --start-chapter 1 --end-chapter 5 --concat
# → output/book/<book>/final_audio/<book>_ch01_<title>.ogg …  and  <book>_full.m4b
```

- `--concat` fuses (0.1s tail-trim per chunk). `--format m4a` / `--bitrate` optional.
- `--speed 0.8` (or `80%`) implies `--concat` and adds a pitch-preserved slowed copy
  (uses `atempo`). Works standalone too: `python client/audio_speed.py file.ogg --speed 0.8`.
- Re-running a fully-generated folder skips synthesis but still fuses + speed-adjusts.

### Web Workflow UI (Tabs for Text + Book)

Run the website to control both workflows from one place:

```bash
python web/app.py
```

Then open `http://localhost:7860`.

What it includes:
- `client_batch_from_text` tab: direct text or `.txt`, voice ref selection/upload, card defaults + override, generate/concat, play + download
- `client_batch_from_book` tab: EPUB/PDF extract + chapter table, chapter range selection, generate/concat, play + download
- `transcribe_audio (ASR)` tab: upload audio file(s), transcribe with Qwen3-ASR-1.7B, download `.txt` transcripts
- Concat-only action for existing intermediary chunk folders
- Saves outputs in project paths (`output/text/<name>/...`, `output/book/<book_name>/...`, `output/asr/<run>/...`)

### Speech-to-Text (ASR, Qwen3-ASR-1.7B on Modal)

One-time setup, then transcribe 30–60+ minute files (or batches) fast:

```bash
modal run asr/download_model.py            # download Qwen/Qwen3-ASR-1.7B to the shared Volume
modal deploy asr/modal_asr_server.py       # deploys ONE web endpoint (...-api.modal.run)
# put the printed URL in .env as ASR_ENDPOINT_URL, then:
python asr/asr_client.py path/to/lecture.m4a --language Auto
modal app stop qwen3-asr-A10               # when done
```

Long files are compressed locally to 16 kHz mono opus (~11 MB/hour) before upload,
processed as an async job (server chunks at quiet boundaries + batches on the GPU),
and polled until done — no HTTP timeout issues. Also available in the web UI.

### Voice Design (create a voice from a text description)

Design a brand-new narrator from a description instead of a reference clip
(`Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`). Because each design call is stochastic,
the pipeline is **design once → clone many**: `create_voice.py` designs the voice a
single time and saves it as a normal `ref/<name>/` profile, which the batch clients
then reuse so the voice stays consistent across a whole book.

```bash
modal run voicedesign/download_model.py       # one-time: download weights to the shared Volume
modal deploy voicedesign/modal_server.py       # deploys generate + settings endpoints
# put the printed generate URL in .env as DESIGN_ENDPOINT_URL, then:

python client/create_voice.py --name grandpa_joe \
  --instruct "A warm, elderly American man with a gentle, unhurried storytelling voice."

# narrate a text file with the designed voice (folder = <txt_stem>__<narrator>):
python client/client_batch_from_text.py --input input/txt/story.txt --narrator grandpa_joe
# → output/text/story__grandpa_joe/

modal app stop qwen3-tts-voice-design-A10      # when done
```

### Concatenate + Compress Audio Output

```bash
# Opus (recommended for size/quality)
python client/book_audio_concat.py --input-dir output/book/<book_name>/intermediary_audio --format ogg --bitrate 48k

# AAC (good for native players)
python client/book_audio_concat.py --input-dir output/book/<book_name>/intermediary_audio --format m4a --bitrate 64k
```

## Development

### Local Testing

```bash
# Run locally (creates ephemeral container)
modal run server/modal_server.py

# Development mode with live reload
modal serve server/modal_server.py
```

### Local WSL2 (pip + GPU)

Run the same server logic locally under WSL2 with a Windows 11 host GPU.

```bash
# WSL2 system deps
sudo apt update
sudo apt install -y \
  python3.11 python3.11-venv python3.11-dev \
  ffmpeg libsndfile1 sox libsox-fmt-all \
  build-essential cmake ninja-build

# Create venv
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# PyTorch with CUDA (WSL2 GPU)
python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.5.1+cu121 torchaudio==2.5.1+cu121

# Local server deps
python -m pip install -r requirements_local.txt

# Optional: flash-attn (match your torch/ABI)
python - <<'PY'
import torch
print(torch.__version__)
print(torch._C._GLIBCXX_USE_CXX11_ABI)
PY

# For torch 2.5 + cu12 + cp311 + cxx11abiFALSE (most common)
python -m pip install --no-cache-dir \
  https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl

# If _GLIBCXX_USE_CXX11_ABI prints True, use the cxx11abiTRUE wheel instead.
# Check the release page to match your torch/py version:
# https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3
```

### Local WSL2 (flash-attn3 stack)

Use a separate venv with torch 2.8 + CUDA 12.8 to enable flash-attn3.

```bash
# Create dedicated venv
python3.11 -m venv .venv_flash3
source .venv_flash3/bin/activate
python -m pip install --upgrade pip

# PyTorch CUDA 12.8 wheels
python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.8.0+cu128 torchaudio==2.8.0+cu128

# Local server deps
python -m pip install -r requirements_local_flash3.txt

# flash-attn3 (matches torch 2.8 + cp311 + cxx11abiFALSE)
python -m pip install --no-cache-dir \
  https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
```

Notes:
- If your `_GLIBCXX_USE_CXX11_ABI` is True, use the `cxx11abiTRUE` wheel instead.
- If the cu128 wheels are not available on your system, stick to the default local setup.

### Attention Backend Choices

Control attention from `server/modal_server.py` using `ATTN_MODE`:

- `sdpa_flash` (recommended): forces PyTorch SDPA flash kernel
- `auto`: let PyTorch decide (flash/mem-efficient/math)
- `flash_attn3`: try `kernels-community/flash-attn3`

`ATTN_MODE` maps to `ATTN_IMPLEMENTATION` internally:
- `sdpa_flash` → `flash_attention_2`
- `auto` → `default`
- `flash_attn3` → `kernels-community/flash-attn3`

Local override (optional):
- export `ATTN_IMPLEMENTATION=flash_attention_2` (force SDPA flash)
- export `ATTN_IMPLEMENTATION=default` (auto)
- export `ATTN_IMPLEMENTATION=kernels-community/flash-attn3`

Optional: pre-download model weights to local disk:

```bash
python local/download_model.py --model-dir models
```

Run the local server:

```bash
python local/local_server.py
```

Endpoints:
- Generate: `http://localhost:8000/generate`
- Health: `http://localhost:8000/health`
- Settings: `http://localhost:8000/settings`

Use the existing client against local server (set `USE_LOCAL = True` in the client file):

```bash
python client/client.py "Hello, local test" -a ref/your_ref.wav -t "your ref text"
```

### Monitoring

```bash
# View logs
modal app logs qwen3-tts-voice-cloner --follow

# View app status
modal app list

# Access container shell
modal shell --app qwen3-tts-voice-cloner
```

## Cost Estimates (A10)

Assumptions from current runs:
- A10 GPU: ~$1.10/hour
- CPU + memory overhead: ~ $0.15/hour
- Total: ~$1.25/hour
- Observed 1/RTF: ~8x to ~11x (varies by settings and batch stability)

Estimated cost per 1 hour of generated audio:
- 1/RTF 8x: 1/8 hour compute -> ~$0.16
- 1/RTF 11x: 1/11 hour compute -> ~$0.11

**Tips to save money:**
- Keep `min_containers=0` (scales to zero)
- Stop app when not needed: `modal app stop qwen3-tts-voice-cloner`

## Modal Concepts Used

1. **Apps**: `modal.App` groups Functions for deployment
2. **Classes**: `@app.cls()` for stateful containers with model loading
3. **Lifecycle Hooks**: `@modal.enter()` runs once on container startup
4. **Volumes**: Persistent storage for model weights
5. **Web Endpoints**: HTTP API via `@modal.fastapi_endpoint()`
6. **Memory Snapshots**: Fast cold starts by restoring container state
7. **Scaling Controls**: `max_containers`, `min_containers` for cost control

## Troubleshooting

### Model Not Found

```bash
# Re-download model to volume
modal run server/download_model.py
```

### Cold Start Taking Too Long

First request may take 30-60s. Subsequent requests are faster. Enable memory snapshots for sub-second cold starts.

### Out of Memory

```python
# In server/modal_server.py, upgrade GPU:
@app.cls(gpu="A10")  # 24GB VRAM
```

### Connection Issues

```bash
# Check app is deployed
modal app list

# Verify endpoint URL
curl https://your-endpoint.modal.run/health
```

## Current A10 Setup Notes

- Stable batch setting: `BATCH_SIZE=20` with chunks just under 60s (about 900-1000 chars).
- Total batch text size over ~19k-20k chars can trigger OOM.
- Long or "runaway" audio can slow a batch; the retry logic handles these chunks but often halves 1/RTF for that batch.
- `PYTORCH_ALLOC_CONF=expandable_segments:True` helps memory fragmentation; cleanup block is currently disabled and needs testing for perf impact.

## Resources

- [Modal Documentation](https://modal.com/docs/)
- [Qwen3 TTS HuggingFace](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice)
- [Modal Pricing](https://modal.com/pricing)

## License

MIT - See LICENSE file for details.
