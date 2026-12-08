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

Pre-converted GGUF weights for [**zonos3-batch**](https://github.com/HectorRguez/zonos3-batch) — an offline C++/CUDA batch engine for [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) (**364× RT** on an NVIDIA L4, ~8 s cold boot, 4.5 GB VRAM).

- **`backbone-f16.gguf`:** Unquantized F16 GGUF converted from Zyphra's safetensors
- **`zac-full.gguf` & `zac-keep2.gguf`:** Pre-packed F16 vocoder GGUFs built with [`zonos3-prepack`](https://github.com/HectorRguez/zonos3-batch/blob/main/cpp/zonos3-prepack.cpp) (`2.0 GB` / `354 MB` vs. upstream F32 `2.2 GB` / `452 MB`) — converts MAT weights to F16 on disk to eliminate cold-start CPU conversion.

![16.5-hour audiobook synthesis time on an NVIDIA L4](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/assets/gpu-benchmarks.svg)

## Listen

| Sample | Audio |
|---|---|
| **Imogen** - full (80-layer) - 135× RT | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/04a-imogen-full.mp3"></audio> |
| **Imogen** - keep2 (10-layer) - **364× RT** | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/04b-imogen-keep2.mp3"></audio> |
| **Fast tier** — Jett (US, `keep2` · **364× RT**) | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/03-jett-explainer.mp3"></audio> |
| **Documentary** — Thaddeus (US, `full` · 135× RT) | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/05-thaddeus-documentary.mp3"></audio> |
| **Spanish** — Rodrigo (`full` · 135× RT) | <audio controls src="https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/mp3/06-rodrigo-spanish.mp3"></audio> |

## Usage

Prebuilt CUDA Docker images (`ghcr.io/hectorrguez/zonos3-batch:{full,keep2}`), Python/Modal examples, and the full architecture writeup are on [GitHub](https://github.com/HectorRguez/zonos3-batch).

## License

Derived from [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) (`a50e141`) under **Apache 2.0** (`LICENSE`, `NOTICE`). Engine code in [`HectorRguez/zonos3-batch`](https://github.com/HectorRguez/zonos3-batch) is **MIT**.
