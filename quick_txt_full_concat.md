# Quick TXT -> Full Audio Concat

This is the fastest way to generate chunked TTS audio from a `.txt` file and then concatenate it into one final file.

## 1) From repo root

```bash
cd /home/anon/code/qwen3tts_modal
```

## 2) Generate chunk WAV files from a text file

```bash
python3 client/client_batch_from_text.py \
  --input input/txt/gorth2.txt \
  --output-dir discord/gorth2
```

What this does:
- Reads `input/txt/gorth2.txt`
- Calls the configured TTS endpoint
- Writes chunk files like `discord/gorth2/gorth2_1.wav`, `gorth2_2.wav`, etc.

## 3) Concatenate chunks into one final audio file

```bash
python3 client/book_audio_concat.py \
  --input-dir discord/gorth2 \
  --basename gorth2 \
  --format ogg \
  --bitrate 48k
```

Output:
- `discord/gorth2/gorth2_full.ogg`

## 4) Optional: output M4A instead of OGG

```bash
python3 client/book_audio_concat.py \
  --input-dir discord/gorth2 \
  --basename gorth2 \
  --format m4a \
  --bitrate 64k
```

Output:
- `discord/gorth2/gorth2_full.m4a`

## Notes

- Make sure your `.env` has a valid `ENDPOINT_URL_A10` (or whichever card you use).
- Default narrator profile is `ref/jeff_hays_0/` unless you pass `--narrator`.
- Re-running generation resumes and skips chunks that already exist in the output directory.
