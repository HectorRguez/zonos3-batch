---
name: zonos3-batch
description: Offline, high-throughput ZONOS3-Mini batch text-to-speech on NVIDIA GPUs (135x–364x real time on an L4) with 27 built-in voices across 10 languages and per-passage hidden-space steering. Use when generating audiobooks, courses, narrated articles, or synthetic speech datasets.
---

# zonos3-batch

`zonos3-batch` synthesizes JSONL passage lists to 44.1 kHz mono PCM16 WAV files using Zyphra's `ZONOS3-Mini` (F16 backbone + ZAC vocoder) on CUDA without PyTorch. One narrator voice is encoded once per process and shared across up to 256 continuously batched passages.

- **Throughput (NVIDIA L4, 24 GB):** `keep2` (10-layer pruned ZAC) runs at **364× RT** (~4.5 GB VRAM); `full` (80-layer ZAC) runs at **135× RT** (~6.5 GB VRAM). Cold boot is ~8 s.
- **Prebuilt images:** `ghcr.io/hectorrguez/zonos3-batch:full` (default `:latest`) and `ghcr.io/hectorrguez/zonos3-batch:keep2`. Both bundle `backbone-f16.gguf` (with pause/phoneme tokens), `zac-{full,keep2}.gguf`, `steer.gguf`, and all 27 voices.
- **Pre-converted GGUFs:** `HectorRguez/ZONOS3-Mini-Batch-GGUF` on Hugging Face (for bare-metal binary runs).

## Input Format (`requests.jsonl`)

One JSON object per line:

```jsonl
{"id": "ch01-0001", "input": "It was a bright cold day in April.", "seed": 42}
{"id": "ch01-0002", "input": "\"Don't open that door!\" he whispered.", "seed": 43, "controls": {"expressive.expressive": 3.0, "delivery.conversational": 2.0}}
{"id": "ch01-0003", "input": "Keep your head down until they pass.", "controls": {"delivery.whisper": 1.5}}
```

Allowed fields per line:
- `id` (required): filename-safe string (`[A-Za-z0-9._-]`, not starting with `.`) → writes `<out-dir>/<id>.wav`.
- `input` (required): non-empty UTF-8 text. Supports pause markers after words/punctuation: `\ue003` (~0.25 s), `\ue004` (~0.5 s), `\ue005` (~1.0 s), `\ue006` (~2.0 s).
- `seed` (optional): integer RNG seed (defaults to deterministic FNV-1a hash of `id`).
- `controls` (optional): object mapping hidden-space direction IDs to numeric doses (merged over CLI `--controls`; set `0` to cancel an inherited CLI control).
- `steer_hold` / `steer_onset_seconds` / `steer_ramp_seconds` (optional): override the bundle's `steer_release` schedule (default: full dose for 4.0 s, linear ramp over 1.0 s to `0.35×` hold; `1.0` keeps dose constant).
- `control_spans` / `control_span_rate` (optional): character-range hidden controls `[{"start": int, "end": int, "controls": {...}}]`.

## Running

### Docker (recommended)

```bash
docker run --rm --gpus all -v "$(pwd)/work:/work" \
  ghcr.io/hectorrguez/zonos3-batch:keep2 \
  --voice cillian --out-dir /work/out /work/requests.jsonl
```

### Python wrapper (`pip install git+https://github.com/HectorRguez/zonos3-batch`)

```python
from zonos3_batch import Engine

engine = Engine(
    "cillian",
    controls={"expressive.expressive": 3.0, "delivery.conversational": 2.0},
)
stats = engine.run(
    [{"id": "0001", "input": "Hello there.", "seed": 7}],
    "out",
    on_result=lambda r: print(r["id"], r["audio_s"]),
)
```

### Modal (serverless L4)

```bash
modal run examples/modal_run.py --voice cillian --variant keep2 --requests book.jsonl --out-dir out
```

## Built-in Voices (27 voices, 10 languages)

| Language | Code | Voices |
|---|---|---|
| English (UK / Irish) | `en_gb` | `rupert` (British M), `imogen` (British F), `cillian` (Irish M) |
| English (US / stylized) | `en_us` | `savannah` (US F), `wyatt` (US M), `jett` (energetic M), `thaddeus` (announcer M), `willow` (ASMR F), `morgana` (witch F), `sakura` (anime F) |
| Spanish | `es` | `rodrigo` (M), `ximena` (F) |
| French | `fr_fr` | `gaspard` (M) |
| German | `de` | `liesel` (F), `wolfgang` (M) |
| Italian | `it` | `ginevra` (F), `lorenzo` (M) |
| Portuguese | `pt_br` | `leonor` (F), `thiago` (M) |
| Mandarin Chinese | `cmn` | `haoran` (energetic M), `meilin` (energetic F) |
| Korean | `ko` | `minjun` (M), `seoyeon` (F) |
| Hindi | `hi` | `ananya` (F), `arjun` (M) |
| Telugu | `te` | `chaitanya` (M), `sravya` (F) |

Custom voices: pass a `.codes.npy` file to `--voice` along with `--language <code>`.

## Hidden-Space Steering Recipes (Safe Doses)

All 39 reference-mode hidden directions act on generated frames only (`L9.attn` source 19; Mandarin source 15), leaving the shared voice prefix KV cache 100% intact and adding zero overhead when unused.

| Goal | Recommended `controls` | Safe range |
|---|---|---|
| Natural warm audiobook narration | `{"expressive.expressive": 3.0, "delivery.conversational": 2.0}` | expressive `[-8, 8]`, conversational `[-4, 4]` |
| Crisp technical explainer | `{"expressive.expressive": 2.5, "delivery.conversational": 1.5}` | — |
| Theatrical / documentary | `{"expressive.expressive": 3.0, "mood.dominance": 1.5}` | mood axes `[-4, 4]` |
| Whispered aside | `{"delivery.whisper": 1.5}` | `[0, 1.5]` (avoid `>= 3`, collapses voicing) |
| Projected / loud | `{"delivery.loud": 1.5}` | `[0, 2.0]` |
| Faster / slower pace | `{"delivery.tempo": 1.0}` / `{"delivery.tempo": -1.0}` | `[-2, 2]` (or process-level `--speaking-rate <bytes/s>`) |
| Emotions (`emotions.*`) | `emotions.happy`, `emotions.sad`, `emotions.angry`, `emotions.serene`, `emotions.confused`, `emotions.scared`, etc. | happy/angry `[0, 4]`, sad/serene `[0, 6]` |

**Rule of thumb:** Keep `controls` within the safe ranges above and leave the bundled `steer_release` default enabled (`onset 4 s, ramp 1 s, hold 0.35`) on long passages so pitch and loudness do not climb into shouting. Only raw embedding-space controls (`identity.*`, `pitch.*`, `texture.*`, `room.*`) are unsupported because `zonos3-batch` uses reference-mode `.codes.npy` voices.

## Operational Tips

- **Streaming consumption:** `zonos3-batch` prints one JSON line per completed WAV (`{"id", "path", "audio_s", "samples", "sha256"}`) on stdout as soon as it is atomically written, followed by a final `{"done": true, ...}` stats line.
- **Graceful stop:** Send `SIGTERM` to stop admitting new passages, finish in-flight slots, and exit cleanly with `"stopped": true`.
- **Loudness mastering:** `rupert` and `savannah` ship calibrated `gain_db` in `voices.json`; for other voices either pass `--gain-db <dB>` or run `ffmpeg loudnorm` post-synthesis.
