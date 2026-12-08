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

Pre-converted GGUF weights for [**zonos3-batch**](https://github.com/HectorRguez/zonos3-batch) — an offline C++/CUDA batch engine for [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) (**364× RT** `keep2` / **135× RT** `full` on an NVIDIA L4, ~8 s cold boot, 4.5–6.5 GB VRAM).

**Why this repo exists (not in upstream [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini)):**
- **`backbone-f16.gguf`:** Unquantized F16 GGUF converted from Zyphra's safetensors — upstream HF only publishes quantized `backbone-ptq*.gguf`, so this gives full F16 quality (matching `sglang-omni` WER/UTMOS) without installing PyTorch to convert it yourself.
- **`zac-full.gguf` & `zac-keep2.gguf`:** Pre-packed F16 vocoder GGUFs built with [`zonos3-prepack`](https://github.com/HectorRguez/zonos3-batch/blob/main/cpp/zonos3-prepack.cpp) (`2.0 GB` / `354 MB` vs. upstream F32 `2.2 GB` / `452 MB`) — converts MAT weights to F16 on disk to eliminate cold-start CPU conversion.

![16.5-hour audiobook synthesis time on an NVIDIA L4](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/assets/gpu-benchmarks.svg)

## Listen

| Sample | Audio |
|---|---|
| **Fiction** — Cillian (Irish, `full` · 135× RT) | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/01-cillian-fiction.mp3"></audio> |
| **Fast tier** — Jett (US, `keep2` · **364× RT**) | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/03-jett-explainer.mp3"></audio> |
| **Documentary** — Thaddeus (US, `full` · 135× RT) | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/05-thaddeus-documentary.mp3"></audio> |
| **Spanish** — Rodrigo (`full` · 135× RT) | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/06-rodrigo-spanish.mp3"></audio> |

<details>
<summary>More samples (full vs. keep2 A/B, style controls &amp; lossless WAVs)</summary>

| Sample | Audio |
|---|---|
| **Vocoder A/B (`full`)** — Imogen (80-layer, 135× RT) | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/04a-imogen-full.mp3"></audio> |
| **Vocoder A/B (`keep2`)** — Imogen (10-layer, 364× RT) | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/04b-imogen-keep2.mp3"></audio> |
| **Dramatic (default)** — Rupert | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/02a-rupert-neutral.mp3"></audio> |
| **Dramatic (expressive)** — Rupert | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/02b-rupert-steered.mp3"></audio> |
| **Whispered aside** — Rupert | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/02c-rupert-whisper.mp3"></audio> |

Lossless 44.1 kHz WAVs, waveform MP4 cards, prompts, and L4 metrics are in [`showcase/`](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/tree/main/showcase).
</details>

## Files

<!-- FILES_TABLE_START -->
| File | Size | SHA-256 | Description |
|---|---:|---|---|
| `backbone-f16.gguf` | 1.65 GB | `f22af7854602` | Unquantized F16 backbone GGUF (+ pause/phoneme text rows) |
| `zac-full.gguf` | 1.97 GB | `4e43bbc628bd` | Pre-packed F16 80-layer ZAC vocoder (135× RT on L4) |
| `zac-keep2.gguf` | 353.4 MB | `f96d39d4c7b4` | Pre-packed F16 10-layer `keep2` ZAC vocoder (364× RT on L4) |
| `showcase/` | — | — | Audio samples (`audio/`, `mp3/`, `cards/`), `manifest.json`, and L4 metrics |
<!-- FILES_TABLE_END -->

## Usage

Grab the standalone Linux x86_64 binary from [GitHub Releases](https://github.com/HectorRguez/zonos3-batch/releases), then download the weights:

```bash
hf download HectorRguez/ZONOS3-Mini-Batch-GGUF backbone-f16.gguf zac-keep2.gguf --local-dir ./models
./zonos3-batch --model ./models/backbone-f16.gguf --zac ./models/zac-keep2.gguf --voice cillian --out-dir out requests.jsonl
```

Prebuilt CUDA Docker images (`ghcr.io/hectorrguez/zonos3-batch:{full,keep2}`), Python/Modal examples, and the full architecture writeup are on [GitHub](https://github.com/HectorRguez/zonos3-batch).

## License

Derived from [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) (`a50e141`) under **Apache 2.0** (`LICENSE`, `NOTICE`). Engine code in [`HectorRguez/zonos3-batch`](https://github.com/HectorRguez/zonos3-batch) is **MIT**.
