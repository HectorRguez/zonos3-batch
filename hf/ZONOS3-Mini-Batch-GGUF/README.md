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

Pre-converted GGUF weights, rebuilt `steer.gguf`, and audio samples for [**zonos3-batch**](https://github.com/HectorRguez/zonos3-batch) — an offline C++/ggml-cuda batch engine for [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) running at **364× real time** (`keep2`, 4.5 GB VRAM) or **135×** (`full`, 6.5 GB VRAM) on an NVIDIA L4 with an ~8 s cold start.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg" />
    <img alt="16.5-hour audiobook on an NVIDIA L4 (warm and cold): zonos3-batch keep2 2m 51s cold vs. sglang-omni keep2 7m 34s cold and Zyphra zonos3-server 38m 13s." src="assets/gpu-benchmarks-light.svg" width="100%" />
  </picture>
</p>

> **Precision note:** `backbone-f16.gguf` is **unquantized F16** (matching `sglang-omni` WER/similarity/UTMOS); only the ZAC vocoder MAT weights are pre-packed F32→F16 on disk (`base_model_relation: quantized` is set for Model Tree linking).

## Listen

| Sample | Voice & Tier | Preview |
|---|---|---|
| Fiction & dialogue | `cillian` · `full` (135× RT) | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/01-cillian-fiction.mp3"></audio> |
| Steering A/B — Neutral (seed `42`) | `rupert` · `full` · unsteered | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/02a-rupert-neutral.mp3"></audio> |
| Steering A/B — Steered (seed `42`) | `rupert` · `full` · `expressive +3, conv +2` | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/02b-rupert-steered.mp3"></audio> |
| Technical explainer | `jett` · `keep2` (**364× RT**) | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/03-jett-explainer.mp3"></audio> |

<details>
<summary>More samples (whisper, full vs. keep2 A/B, documentary, Spanish) &amp; lossless WAVs</summary>

| Sample | Voice & Tier | Preview |
|---|---|---|
| Whispered aside | `rupert` · `full` · `whisper +1.5` | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/02c-rupert-whisper.mp3"></audio> |
| Vocoder A/B — `full` (80L, seed `404`) | `imogen` · `full` (135× RT) | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/04a-imogen-full.mp3"></audio> |
| Vocoder A/B — `keep2` (10L, seed `404`) | `imogen` · `keep2` (364× RT) | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/04b-imogen-keep2.mp3"></audio> |
| Documentary | `thaddeus` · `full` · `dominance +1.5` | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/05-thaddeus-documentary.mp3"></audio> |
| Spanish fiction | `rodrigo` (`es`) · `full` | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/06-rodrigo-spanish.mp3"></audio> |

Lossless 44.1 kHz WAVs, waveform MP4 cards, prompts, and L4 metrics live in [`showcase/`](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/tree/main/showcase).
</details>

## Files

<!-- FILES_TABLE_START -->
| File | Description |
|---|---|
| `backbone-f16.gguf` | Unquantized F16 backbone + official pause/phoneme text rows |
| `zac-full.gguf` | Pre-packed 80-layer ZAC vocoder (135× RT on L4) |
| `zac-keep2.gguf` | Pre-packed 10-layer `keep2` ZAC vocoder (364× RT on L4) |
| `steer.gguf` | Rebuilt `studio_mect60k_x10` steering bundle with `steer_release` |
| `showcase/` | Audio samples (`audio/`, `mp3/`, `cards/`), `manifest.json`, and L4 metrics |
<!-- FILES_TABLE_END -->

## Usage

Grab the standalone Linux x86_64 binary from [GitHub Releases](https://github.com/HectorRguez/zonos3-batch/releases) (bundles `steer.gguf` and the upstream voice references), then download the weights:

```bash
hf download HectorRguez/ZONOS3-Mini-Batch-GGUF backbone-f16.gguf zac-keep2.gguf --local-dir ./models
./zonos3-batch --model ./models/backbone-f16.gguf --zac ./models/zac-keep2.gguf --voice cillian --out-dir out requests.jsonl
```

Prebuilt CUDA Docker images (`ghcr.io/hectorrguez/zonos3-batch:{full,keep2}`), Python/Modal examples, steering docs, and the architecture writeup live on [GitHub](https://github.com/HectorRguez/zonos3-batch). Default voice references are hosted upstream in [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini/tree/main/gguf/voices).

## License

Derived from [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) (`a50e141`) under **Apache 2.0** (`LICENSE`, `NOTICE`). Engine code in [`HectorRguez/zonos3-batch`](https://github.com/HectorRguez/zonos3-batch) is **MIT**.
