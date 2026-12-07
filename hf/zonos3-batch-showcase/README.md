---
license: apache-2.0
task_categories:
  - text-to-speech
language:
  - en
  - es
tags:
  - audio
  - text-to-speech
  - tts
  - zonos3
  - zonos3-mini
  - showcase
configs:
  - config_name: default
    data_files:
      - split: train
        path: metadata.jsonl
---

# zonos3-batch Showcase

Lossless 44.1 kHz WAV audio samples, 192 kbps MP3 previews, transcripts, and exact seeds/steering recipes generated with [**zonos3-batch**](https://github.com/HectorRguez/zonos3-batch) on an NVIDIA L4 using [`HectorRguez/ZONOS3-Mini-Batch-GGUF`](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF) (derived from [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini)).

Every clip below was synthesized offline in a single batched pass, loudness-matched to `-16 LUFS` / `-1.5 dBTP` for fair listening comparisons, and paired with its exact `requests.jsonl` inputs.

## Clips & A/B Comparisons

| ID | Showcase | Voice | Decoder | Speed (L4) | Hidden-Space Controls (`L9.attn`) |
|---|---|---|---|---|---|
| `01-cillian-fiction` | Warm fiction & dialogue with pause markers | `cillian` (`en_gb`, Irish) | `full` (80L) | 135× RT | `expressive.expressive: 3.0`, `delivery.conversational: 2.0` |
| `02a-rupert-neutral` | Steering A/B — Neutral baseline (seed 42) | `rupert` (`en_gb`, British) | `full` (80L) | 135× RT | unsteered |
| `02b-rupert-steered` | Steering A/B — Steered (same text & seed 42) | `rupert` (`en_gb`, British) | `full` (80L) | 135× RT | `expressive.expressive: 3.0`, `delivery.conversational: 2.0` |
| `02c-rupert-whisper` | Steering A/B — Whispered aside (seed 43) | `rupert` (`en_gb`, British) | `full` (80L) | 135× RT | `delivery.whisper: 1.5` |
| `03-jett-explainer` | Technical explainer on continuous batching | `jett` (`en_us`, energetic) | `keep2` (10L) | 364× RT | `expressive.expressive: 2.5`, `delivery.conversational: 1.5` |
| `04a-imogen-full` | Vocoder A/B — Full 80-layer ZAC (seed 404) | `imogen` (`en_gb`, British) | `full` (80L) | 135× RT | `expressive.expressive: 2.5`, `delivery.conversational: 1.5` |
| `04b-imogen-keep2` | Vocoder A/B — Pruned 10-layer `keep2` (same seed 404) | `imogen` (`en_gb`, British) | `keep2` (10L) | 364× RT | `expressive.expressive: 2.5`, `delivery.conversational: 1.5` |
| `05-thaddeus-documentary` | Documentary narration with pause marker | `thaddeus` (`en_us`, announcer) | `full` (80L) | 135× RT | `expressive.expressive: 3.0`, `mood.dominance: 1.5` |
| `06-rodrigo-spanish` | Multilingual Spanish fiction with pause marker | `rodrigo` (`es`, Spanish) | `full` (80L) | 135× RT | `expressive.expressive: 3.0`, `delivery.conversational: 2.0` |

## Reproduce

```bash
git clone https://github.com/HectorRguez/zonos3-batch
cd zonos3-batch
python3 samples/synthesize.py --docker --raw-dir samples/raw --out-dir samples/out
```

## Links

- **GitHub repo & benchmarks:** [github.com/HectorRguez/zonos3-batch](https://github.com/HectorRguez/zonos3-batch)
- **Pre-converted GGUF weights:** [HectorRguez/ZONOS3-Mini-Batch-GGUF](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF)
- **Upstream model:** [Zyphra/ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini)
