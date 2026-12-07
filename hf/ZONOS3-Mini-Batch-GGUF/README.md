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

Pre-converted, zero-cold-start GGUF weights and assets for [**zonos3-batch**](https://github.com/HectorRguez/zonos3-batch) — an offline, continuously batched CUDA engine for [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) running at **364× real time** (`keep2`) / **135× real time** (`full`) on a single NVIDIA L4 with an **~8 s cold start** and **4.5–6.5 GB VRAM**.

> **Precision note:** Despite Hugging Face's `base_model_relation: quantized` tag used for GGUF Model Tree linking, the backbone weights here are **unquantized F16** (matching `sglang-omni` quality within run-to-run noise: 3.76% vs. 3.63% WER, 97.10 vs. 97.02 speaker similarity, 4.42 vs. 4.44 UTMOS on `keep2`).

## Files Included

| File | Description |
|---|---|
| `backbone-f16.gguf` | Unquantized F16 GGUF conversion of `Zyphra/ZONOS3-Mini` (`lm/zonos3_mini`) with official pause, start, and phoneme text rows (`pause_tokens_s5000.pt`) appended (bit-for-bit identical on plain text). |
| `zac-full.gguf` | Pre-packed 80-layer ZAC audio decoder (`zonos3-prepack`: MAT weights pre-converted F32→F16 on disk for zero cold-start CPU conversion). |
| `zac-keep2.gguf` | Pre-packed pruned 10-layer ZAC audio decoder (`keep2` tier — 364× RT on NVIDIA L4). |
| `steer.gguf` | Official `studio_mect60k_x10` steering bundle (39 reference-mode hidden-space directions on `L9.attn` / source 19 + Mandarin source 15) with calibrated `steer_release` defaults (`onset 4 s, ramp 1 s, hold 0.35`). |
| `voices/` | All 27 pre-encoded official Zyphra `.codes.npy` voices across 10 languages + `voices.json` registry. |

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

## Links

- **Code, benchmarks & architecture writeup:** [github.com/HectorRguez/zonos3-batch](https://github.com/HectorRguez/zonos3-batch)
- **Audio showcase & A/B comparisons:** [HectorRguez/zonos3-batch-showcase](https://huggingface.co/datasets/HectorRguez/zonos3-batch-showcase)
- **Upstream base model & weights:** [Zyphra/ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini)

## License & Attribution

- Model weights, ZAC decoders, steering directions, and voice references are derived from [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) under the **Apache 2.0** license.
- Engine code in `HectorRguez/zonos3-batch` is **MIT** licensed.
