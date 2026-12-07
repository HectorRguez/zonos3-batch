---
license: apache-2.0
base_model: Zyphra/ZONOS3-Mini
base_model_relation: quantized
pipeline_tag: text-to-speech
language:
  - en
  - es
  - fr
  - de
  - it
  - pt
  - zh
  - ko
  - hi
  - te
tags:
  - gguf
  - ggml
  - zonos3
  - zonos3-mini
  - text-to-speech
  - tts
  - cuda
  - offline-tts
  - audiobooks
---

# ZONOS3-Mini-Batch-GGUF

Pre-converted, zero-cold-start GGUF weights, steering directions, 27 voices, and audio showcase for [**zonos3-batch**](https://github.com/HectorRguez/zonos3-batch) — an offline, continuously batched CUDA engine for [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) running at **364× real time** (`keep2`) / **135× real time** (`full`) on a single NVIDIA L4 with an **~8 s cold start** and **4.5–6.5 GB VRAM**.

> **Precision note:** Despite Hugging Face's `base_model_relation: quantized` tag used for GGUF Model Tree linking, the backbone weights here are **unquantized F16** (matching `sglang-omni` quality within run-to-run noise: 3.76% vs. 3.63% WER, 97.10 vs. 97.02 speaker similarity, 4.42 vs. 4.44 UTMOS on `keep2`).

## Listen (Showcase)

All 9 renders below (6 showcase scenarios including two same-seed A/B comparisons) were synthesized offline on an NVIDIA L4 with `zonos3-batch` and loudness-matched to `-16 LUFS` / `-1.5 dBTP`. Lossless 44.1 kHz WAVs, 720×110 waveform MP4 cards, exact JSONL inputs, and L4 run metrics live under [`showcase/`](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/tree/main/showcase).

| Clip | Voice | Decoder & Speed (L4) | Hidden-Space Controls (`L9.attn`) | Preview & Downloads |
|---|---|---|---|---|
| **1. Warm fiction & dialogue** (with pause markers) | `cillian` (`en_gb`, Irish) | `full` (80L · 135× RT) | `expressive +3.0, conversational +2.0` | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/01-cillian-fiction.mp3"></audio><br>[WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/01-cillian-fiction.wav) · [MP4 card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/01-cillian-fiction.mp4) |
| **2A. Steering A/B — Neutral baseline** (seed `42`) | `rupert` (`en_gb`, British) | `full` (80L · 135× RT) | unsteered | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/02a-rupert-neutral.mp3"></audio><br>[WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/02a-rupert-neutral.wav) · [MP4 card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/02a-rupert-neutral.mp4) |
| **2B. Steering A/B — Steered** (same text & seed `42`) | `rupert` (`en_gb`, British) | `full` (80L · 135× RT) | `expressive +3.0, conversational +2.0` | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/02b-rupert-steered.mp3"></audio><br>[WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/02b-rupert-steered.wav) · [MP4 card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/02b-rupert-steered.mp4) |
| **2C. Steering A/B — Whispered aside** (seed `43`) | `rupert` (`en_gb`, British) | `full` (80L · 135× RT) | `delivery.whisper +1.5` | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/02c-rupert-whisper.mp3"></audio><br>[WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/02c-rupert-whisper.wav) · [MP4 card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/02c-rupert-whisper.mp4) |
| **3. Technical explainer** (fast tier) | `jett` (`en_us`, energetic) | `keep2` (10L · **364× RT**) | `expressive +2.5, conversational +1.5` | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/03-jett-explainer.mp3"></audio><br>[WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/03-jett-explainer.wav) · [MP4 card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/03-jett-explainer.mp4) |
| **4A. Vocoder A/B — Full 80-layer** (seed `404`) | `imogen` (`en_gb`, British) | `full` (80L · 135× RT) | `expressive +2.5, conversational +1.5` | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/04a-imogen-full.mp3"></audio><br>[WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/04a-imogen-full.wav) · [MP4 card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/04a-imogen-full.mp4) |
| **4B. Vocoder A/B — Pruned `keep2`** (same seed `404`) | `imogen` (`en_gb`, British) | `keep2` (10L · **364× RT**) | `expressive +2.5, conversational +1.5` | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/04b-imogen-keep2.mp3"></audio><br>[WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/04b-imogen-keep2.wav) · [MP4 card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/04b-imogen-keep2.mp4) |
| **5. Documentary narration** (with pause marker) | `thaddeus` (`en_us`, announcer) | `full` (80L · 135× RT) | `expressive +3.0, dominance +1.5` | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/05-thaddeus-documentary.mp3"></audio><br>[WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/05-thaddeus-documentary.wav) · [MP4 card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/05-thaddeus-documentary.mp4) |
| **6. Multilingual Spanish fiction** (with pause marker) | `rodrigo` (`es`, Spanish) | `full` (80L · 135× RT) | `expressive +3.0, conversational +2.0` | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/06-rodrigo-spanish.mp3"></audio><br>[WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/06-rodrigo-spanish.wav) · [MP4 card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/06-rodrigo-spanish.mp4) |

## Files Included

| Path | Description |
|---|---|
| `backbone-f16.gguf` | Unquantized F16 GGUF conversion of `Zyphra/ZONOS3-Mini` (`lm/zonos3_mini`) with official pause, start, and phoneme text rows (`pause_tokens_s5000.pt`) appended (bit-for-bit identical on plain text). |
| `zac-full.gguf` | Pre-packed 80-layer ZAC audio decoder (`zonos3-prepack`: MAT weights pre-converted F32→F16 on disk for zero cold-start CPU conversion). |
| `zac-keep2.gguf` | Pre-packed pruned 10-layer ZAC audio decoder (`keep2` tier — 364× RT on NVIDIA L4). |
| `steer.gguf` | Official `studio_mect60k_x10` steering bundle (39 reference-mode hidden-space directions on `L9.attn` / source 19 + Mandarin source 15) with calibrated `steer_release` defaults (`onset 4 s, ramp 1 s, hold 0.35`). |
| `voices/` | All 27 pre-encoded official Zyphra `.codes.npy` voices across 10 languages + `voices.json` registry. |
| `showcase/` | Showcase lossless WAVs (`audio/`), 192 kbps MP3s (`mp3/`), 720×110 captioned waveform MP4 cards (`cards/`), `manifest.json`, `requests.jsonl`, `metadata.jsonl`, and L4 `metrics.json`. |

## Quickstart

### Option 1 — Prebuilt Docker image (weights already bundled)

```bash
# 364x RT pruned 10-layer keep2 tier (4.5 GB VRAM)
docker run --rm --gpus all -v "$(pwd)/work:/work" \
  ghcr.io/hectorrguez/zonos3-batch:keep2 \
  --voice cillian --out-dir /work/out /work/requests.jsonl

# 135x RT full 80-layer tier (6.5 GB VRAM)
docker run --rm --gpus all -v "$(pwd)/work:/work" \
  ghcr.io/hectorrguez/zonos3-batch:full \
  --voice cillian --out-dir /work/out /work/requests.jsonl
```

### Option 2 — Standalone Linux x86_64 binary + these GGUFs

Download `zonos3-batch-linux-x86_64.tar.gz` from [GitHub Releases](https://github.com/HectorRguez/zonos3-batch/releases) and pull these weights:

```bash
huggingface-cli download HectorRguez/ZONOS3-Mini-Batch-GGUF \
  backbone-f16.gguf zac-keep2.gguf steer.gguf --local-dir ./models

./zonos3-batch \
  --model ./models/backbone-f16.gguf \
  --zac ./models/zac-keep2.gguf \
  --steer ./models/steer.gguf \
  --voice cillian --out-dir out requests.jsonl
```

### Reproduce the Showcase

```bash
git clone https://github.com/HectorRguez/zonos3-batch
cd zonos3-batch
python3 samples/synthesize.py --docker --raw-dir samples/raw --out-dir samples/out
```

## Links

- **Code, benchmarks & architecture writeup:** [github.com/HectorRguez/zonos3-batch](https://github.com/HectorRguez/zonos3-batch)
- **Upstream base model & weights:** [Zyphra/ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini)

## License & Attribution

- Model weights, ZAC decoders, steering directions, and voice references are derived from [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) under the **Apache 2.0** license.
- Engine code and showcase scripts in `HectorRguez/zonos3-batch` are **MIT** licensed.
