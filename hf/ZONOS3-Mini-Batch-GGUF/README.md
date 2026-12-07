---
license: apache-2.0
base_model: Zyphra/ZONOS3-Mini
base_model_relation: quantized
library_name: gguf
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

[GitHub Engine & Writeup](https://github.com/HectorRguez/zonos3-batch) · [Docker & Binary Releases](https://github.com/HectorRguez/zonos3-batch/releases) · [Agent Skill](https://github.com/HectorRguez/zonos3-batch/blob/main/skills/zonos3-batch/SKILL.md) · [Built for audioepub.com](https://audioepub.com) · [Base Model: Zyphra/ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini)

Pre-converted, zero-cold-start GGUF weights, hidden-space steering directions, 27 pre-encoded voices, and the audio showcase for [**zonos3-batch**](https://github.com/HectorRguez/zonos3-batch) — an offline, continuously batched C++/ggml-cuda engine for [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) running at **364× real time** (`keep2`) and **135× real time** (`full`) on a single NVIDIA L4 with an **~8 s cold start** and **4.5–6.5 GB VRAM** (no PyTorch).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg" />
    <img alt="Time to synthesize a 16.5-hour book on an NVIDIA L4, warm and cold: Zyphra zonos3-server 38m 13s; sglang-omni full 10m 00s warm / 13m 55s cold; zonos3-batch full 7m 20s warm / 7m 28s cold; sglang-omni keep2 4m 13s warm / 7m 34s cold; zonos3-batch keep2 2m 43s warm / 2m 51s cold." src="assets/gpu-benchmarks-light.svg" width="100%" />
  </picture>
</p>

> **Precision note:** Hugging Face's `base_model_relation: quantized` metadata is set so this repository links cleanly in [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini)'s Model Tree, but the backbone weights here (`backbone-f16.gguf`) are **unquantized F16** (with an F16 KV cache). Only the ZAC vocoder MAT weights are pre-packed F32→F16 on disk by `zonos3-prepack` to eliminate cold-start CPU conversion. Quality stays within run-to-run noise of `sglang-omni` (`keep2`: **3.76%** vs. 3.63% Whisper WER, **97.10** vs. 97.02 WavLM speaker similarity, **4.42** vs. 4.44 UTMOS).

## Benchmarks (NVIDIA L4, 24 GB VRAM)

Measured on the same 16.5-hour audiobook (5,558 passages, narrator `rupert`, F16 backbone & KV cache; full numbers in [`showcase/metrics/l4_benchmarks.json`](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/blob/main/showcase/metrics/l4_benchmarks.json)):

| Engine | ZAC Decoder | Speed (L4) | Warm Book | Cold Book | Peak VRAM | Batch Slots |
|---|---|---:|---:|---:|---:|---:|
| Zyphra `zonos3-server` | `full` (80L) | 25.9× RT | 38 m 13 s | — | — | — |
| `sglang-omni` | `full` (80L) | 99.0× RT | 10 m 00 s | 13 m 55 s | 20.0 GB | 64 |
| **`zonos3-batch`** | **`full` (80L)** | **135.0× RT** | **7 m 20 s** | **7 m 28 s** | **6.5 GB** | **256** |
| `sglang-omni` | `keep2` (10L) | 235.0× RT | 4 m 13 s | 7 m 34 s | 20.0 GB | 64 |
| **`zonos3-batch`** | **`keep2` (10L)** | **363.7× RT** | **2 m 43 s** | **2 m 51 s** | **4.5 GB** | **256** |

## Listen (Showcase)

All 9 renders below (6 scenarios, including two exact same-seed A/B comparisons) are synthesized offline on an NVIDIA L4 with `zonos3-batch`, using ZONOS3-Mini's native hidden-space steering (`steer.gguf` on `L9.attn` with steer-then-hold) and loudness-matched to `-16 LUFS` / `-1.5 dBTP`. Lossless 44.1 kHz WAVs, 192 kbps MP3 previews, 720×110 captioned waveform MP4 cards, exact JSONL inputs, and L4 run metrics live under [`showcase/`](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/tree/main/showcase).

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

<!-- FILES_TABLE_START -->
| Path | Description |
|---|---|
| `backbone-f16.gguf` | Unquantized F16 GGUF conversion of `Zyphra/ZONOS3-Mini` (`lm/zonos3_mini`) with official pause, start, and phoneme text rows (`pause_tokens_s5000.pt`) appended (bit-for-bit identical on plain text). |
| `zac-full.gguf` | Pre-packed 80-layer ZAC audio decoder (`zonos3-prepack`: MAT weights pre-converted F32→F16 on disk for zero cold-start CPU conversion). |
| `zac-keep2.gguf` | Pre-packed pruned 10-layer ZAC audio decoder (`keep2` tier — 364× RT on NVIDIA L4). |
| `steer.gguf` | Official `studio_mect60k_x10` steering bundle built from commit `a50e141` (39 reference-mode hidden-space directions on `L9.attn` / source 19 + Mandarin source 15) with calibrated `steer_release` defaults (`onset 4 s, ramp 1 s, hold 0.35`). |
| `voices/` | All 27 pre-encoded official Zyphra `.codes.npy` reference voices across 10 languages + `voices.json` registry (only `.codes.npy` files used by `zonos3-batch` are included). |
| `showcase/` | Lossless 44.1 kHz WAVs (`audio/`), 192 kbps MP3 previews (`mp3/`), 720×110 captioned waveform MP4 cards (`cards/`), `manifest.json`, `requests.jsonl`, `metadata.jsonl`, and L4 metrics (`metrics.json`, `metrics/l4_benchmarks.json`). |
<!-- FILES_TABLE_END -->

## Quickstart

Create a `requests.jsonl` file (one passage per line, with optional `seed`, pause markers `\ue003`/`\ue004`/`\ue005`/`\ue006`, and per-passage hidden-space `controls`):

```jsonl
{"id": "ch01-0001", "input": "It was a bright cold day in April, and the clocks were striking thirteen.", "seed": 42}
{"id": "ch01-0002", "input": "\"Don't open that door!\" he whispered.\ue003 \"Every light in the harbor just went out.\"", "seed": 43, "controls": {"expressive.expressive": 3.0, "delivery.conversational": 2.0}}
```

### Option 1 — Prebuilt Docker image (weights, `steer.gguf` & 27 voices bundled)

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

Download `zonos3-batch-linux-x86_64.tar.gz` from [GitHub Releases](https://github.com/HectorRguez/zonos3-batch/releases) (`v0.2.0`+; already bundles `steer.gguf` and all 27 `voices/`) and pull the pre-converted GGUF weights with the Hugging Face CLI:

```bash
hf download HectorRguez/ZONOS3-Mini-Batch-GGUF \
  backbone-f16.gguf zac-keep2.gguf --local-dir ./models

./zonos3-batch \
  --model ./models/backbone-f16.gguf \
  --zac ./models/zac-keep2.gguf \
  --voice cillian --out-dir out requests.jsonl
```

If building from source without the release tarball, also download `steer.gguf` and `voices/*` from this repo and pass `--steer ./models/steer.gguf --voices-dir ./models/voices`.

### Option 3 — Serverless NVIDIA L4 via Modal

```bash
git clone https://github.com/HectorRguez/zonos3-batch && cd zonos3-batch
pip install modal && modal setup
modal run examples/modal_run.py --voice cillian --variant keep2
```

### Reproduce the Showcase

```bash
git clone https://github.com/HectorRguez/zonos3-batch && cd zonos3-batch
python3 samples/synthesize.py --docker --raw-dir samples/raw --out-dir samples/out
```

## 27 Built-in Voices (10 Languages)

| Language | Code | Voices (`--voice`) |
|---|---|---|
| English (UK / Irish) | `en_gb` | `rupert`, `imogen`, `cillian` |
| English (US / stylized) | `en_us` | `savannah`, `wyatt`, `jett`, `thaddeus`, `willow`, `morgana`, `sakura` |
| Spanish | `es` | `rodrigo`, `ximena` |
| French | `fr_fr` | `gaspard` |
| German | `de` | `liesel`, `wolfgang` |
| Italian | `it` | `ginevra`, `lorenzo` |
| Portuguese | `pt_br` | `leonor`, `thiago` |
| Mandarin Chinese | `cmn` | `haoran`, `meilin` |
| Korean | `ko` | `minjun`, `seoyeon` |
| Hindi | `hi` | `ananya`, `arjun` |
| Telugu | `te` | `chaitanya`, `sravya` |

Any custom `.codes.npy` voice reference also works via `--voice path/to/voice.codes.npy --language <code>`.

## Links

- **Engine, benchmarks & deep-dive writeup:** [github.com/HectorRguez/zonos3-batch](https://github.com/HectorRguez/zonos3-batch)
- **Standalone Linux x86_64 releases:** [github.com/HectorRguez/zonos3-batch/releases](https://github.com/HectorRguez/zonos3-batch/releases)
- **Built for:** [audioepub.com](https://audioepub.com)
- **Upstream base model & weights:** [Zyphra/ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini)

## License & Attribution

- Model weights, ZAC decoders, steering directions (`steer.gguf`), and voice references are derived from [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) (commit `a50e14117d99181ba7f28047b451ba03ba1a09a9`) under the **Apache 2.0** license (`LICENSE` and `NOTICE` included verbatim in this repository).
- Engine code, CUDA kernels, Python wrapper, and showcase scripts in [`HectorRguez/zonos3-batch`](https://github.com/HectorRguez/zonos3-batch) are **MIT** licensed.
