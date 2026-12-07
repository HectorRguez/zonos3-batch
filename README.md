# zonos3-batch

[Listen](#listen) · [Benchmarks](#5-summary) · [Quickstart](#quickstart) · [Pre-converted GGUFs (HF)](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF) · [Releases](https://github.com/HectorRguez/zonos3-batch/releases) · [Agent Skill](skills/zonos3-batch/SKILL.md)

Zyphra's online speech server for ZONOS3-Mini, `zonos3-server`, is ready in 1–3 s but synthesizes at 26× real time.

Zyphra recommends [sglang-omni](https://github.com/sgl-project/sglang-omni) for high-throughput applications, but it is built to stay warm 24/7: a cold start takes 3–4 minutes on its ~19 GB image.

The goal of this project is matching (or exceeding) `sglang-omni`'s throughput with the C++ server's boot, for offline jobs where every passage is read by the same narrator: audiobooks, courses, long articles, synthetic speech datasets.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=14" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=14" />
    <img alt="Time to synthesize a 16.5-hour book on an NVIDIA L4, warm (model loaded) and cold (boot included): Zyphra zonos3-server 38 m 13 s (off the scale); sglang-omni full 10 m 00 s warm, 13 m 55 s cold; zonos3-batch full 7 m 20 s warm, 7 m 28 s cold; sglang-omni keep2 4 m 13 s warm, 7 m 34 s cold; zonos3-batch keep2 2 m 43 s warm, 2 m 51 s cold." src="assets/gpu-benchmarks-light.svg?v=14" width="100%" />
  </picture>
</p>

<sub>NVIDIA L4, F16 weights, same book and narrator. Cold adds the boot, from container start to the model being ready.</sub>

## Listen

Every clip below is synthesized offline on an NVIDIA L4 with `zonos3-batch` using ZONOS3-Mini's native hidden-space steering (`steer.gguf` on `L9.attn`, with steer-then-hold so long passages stay expressive without climbing) and the 27 bundled Zyphra voices. Play all 9 clips inline with HTML5 audio on [`HectorRguez/ZONOS3-Mini-Batch-GGUF#listen-showcase`](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF#listen-showcase); prompts, seeds, and card-rendering scripts live in [`samples/`](samples/manifest.json).

1. **Warm fiction & dialogue with pause markers** — `cillian` (`en_gb`, Irish) · `full` (80L, 135× RT) · `expressive +3.0, conversational +2.0`
   [MP4 waveform card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/01-cillian-fiction.mp4) · [Lossless WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/01-cillian-fiction.wav)
   <!-- Optional GitHub inline video embed once rendered: paste user-attachments MP4 URL -->

2. **Neutral vs. Steered A/B (exact same dramatic passage & seed `42`)** — `rupert` (`en_gb`, British) · `full` (80L, 135× RT)
   - **A · Unsteered baseline:** [MP4 card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/02a-rupert-neutral.mp4) · [Lossless WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/02a-rupert-neutral.wav)
   - **B · Steered (`expressive +3.0, conversational +2.0`):** [MP4 card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/02b-rupert-steered.mp4) · [Lossless WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/02b-rupert-steered.wav)

3. **Energetic technical explainer** — `jett` (`en_us`) · `keep2` (10L, **364× RT**) · `expressive +2.5, conversational +1.5`
   [MP4 waveform card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/03-jett-explainer.mp4) · [Lossless WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/03-jett-explainer.wav)

<details>
<summary>More samples: whisper aside, full (80L) vs. keep2 (10L) A/B, documentary &amp; Spanish</summary>

- **Whispered aside (`delivery.whisper +1.5`)** — `rupert` (`en_gb`, seed `43`) · `full` (80L, 135× RT)
  [MP4 card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/02c-rupert-whisper.mp4) · [Lossless WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/02c-rupert-whisper.wav)
- **Vocoder A/B: Full 80-layer vs. Pruned 10-layer `keep2` (same passage, controls & seed `404`)** — `imogen` (`en_gb`, British) · `expressive +2.5, conversational +1.5`
  - **A · `full` (80L, 135× RT):** [MP4 card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/04a-imogen-full.mp4) · [Lossless WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/04a-imogen-full.wav)
  - **B · `keep2` (10L, 364× RT):** [MP4 card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/04b-imogen-keep2.mp4) · [Lossless WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/04b-imogen-keep2.wav)
- **Documentary narration** — `thaddeus` (`en_us`, announcer) · `full` (80L, 135× RT) · `expressive +3.0, dominance +1.5`
  [MP4 card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/05-thaddeus-documentary.mp4) · [Lossless WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/05-thaddeus-documentary.wav)
- **Multilingual Spanish fiction** — `rodrigo` (`es`) · `full` (80L, 135× RT) · `expressive +3.0, conversational +2.0`
  [MP4 card](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/cards/06-rodrigo-spanish.mp4) · [Lossless WAV](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF/resolve/main/showcase/audio/06-rodrigo-spanish.wav)

</details>

## Contents

- [Listen](#listen)
- [1. Architecture](#1-architecture)
- [2. Continuous batching](#2-continuous-batching)
- [3. The decode loop on the GPU](#3-the-decode-loop-on-the-gpu)
- [4. The vocoder on the GPU](#4-the-vocoder-on-the-gpu)
- [5. Summary](#5-summary)
- [Quickstart](#quickstart) · [Steering & voices](#steering-and-voices)

## 1. Architecture

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=2" />
    <img alt="Pipeline: passages are read from a JSONL file, one per line; on the GPU the backbone language model and the sampler run a decode loop over up to 256 passages at once, conditioned on a narrator voice encoded once, and the vocoder turns the tokens into 44.1 kHz audio; back on the CPU each passage is mastered and written to its own WAV file as soon as it finishes." src="assets/architecture-light.svg?v=2" width="100%" />
  </picture>
</p>

Passages come in as a JSONL file and leave as WAV files; everything in between runs on the GPU. The narrator voice is encoded once, and its KV cache is shared by every passage. Each decode step of ZONOS3-Mini's backbone (gated-delta-net and attention layers with a mixture-of-experts FFN) advances up to 256 passages by one frame, 1/15 s of audio, and the sampler picks that frame's 10 codebook tokens. When a passage finishes, the ZAC vocoder turns its tokens into a 44.1 kHz waveform (`keep2` is Zyphra's pruned 10-layer decoder, `full` the original 80-layer one), which is mastered on the CPU and written to its own WAV file.

## 2. Continuous batching

The starting point is Zyphra's `zonos3-server` on stock ggml-cuda: **26×** real time, with the GPU idle 41% of the time.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/step-0-dark.svg?v=5" />
    <source media="(prefers-color-scheme: light)" srcset="assets/step-0-light.svg?v=5" />
    <img alt="Baseline, Zyphra zonos3-server: 39 ms of L4 GPU time per second of audio, 25.9x real time. Backbone 48%, Vocoder 10%, Host-GPU copies 1%, GPU idle 41%." src="assets/step-0-light.svg?v=5" width="100%" />
  </picture>
</p>

A few passages at a time can't fill an L4. Each decode step reads all of the backbone's weights out of GPU memory to advance each passage by one frame, in dozens of tiny kernels with the host in between. Keeping hundreds of passages in flight amortizes every weight read across all of them.

Fixed batches stall on books because short dialogue finishes long before dense paragraphs. With [continuous batching](https://www.usenix.org/conference/osdi22/presentation/yu), finished slots are evicted and refilled immediately so the batch stays full from start to finish.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/batching-timeline-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/batching-timeline-light.svg?v=2" />
    <img alt="Continuous batching timeline comparing serial, fixed batches, and continuous batching" src="assets/batching-timeline-light.svg?v=2" width="100%" />
  </picture>
</p>

Because every passage shares one narrator voice, the voice prompt's [KV cache](https://huggingface.co/docs/transformers/kv_cache) is computed once on the GPU and reused by every slot, which cuts prefill by **3.1×**. Each slot's KV cache is sized to the longest passage it can hold (`slot_cap = 1,536` rows vs. `sglang-omni`'s `8,192`), so 256 slots peak at **4.5 GB** of VRAM with `keep2` and **6.5 GB** with `full`; `sglang-omni` uses **20.0 GB** at 64 requests on the same 24 GB L4.

With 128 continuously batched slots in a dedicated batch binary (`zonos3-batch`), the GPU time per second of audio falls from 39 to **5.79 ms** and the book synthesizes at **173×** real time, within reach of `sglang-omni`'s 235×.

## 3. The decode loop on the GPU

After batching, half of the GPU's time goes to round trips through the host:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/step-1-dark.svg?v=5" />
    <source media="(prefers-color-scheme: light)" srcset="assets/step-1-light.svg?v=5" />
    <img alt="With continuous batching: 5.79 ms of L4 GPU time per second of audio, 173x real time. Backbone 27%, Vocoder 22%, Host-GPU copies 32%, GPU idle 18%. Target: Host-GPU copies and GPU idle." src="assets/step-1-light.svg?v=5" width="100%" />
  </picture>
</p>

Every decode step copies each slot's ~41,000 logits to the host (about 21 MB at 128 slots), and the backbone can't start the next step until the CPU has sampled from them and sent the tokens back. The fix keeps the whole decode loop on the device, so the GPU never waits for the host:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/decode-loop-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/decode-loop-light.svg?v=1" />
    <img alt="One decode step before and after. Before: the GPU runs a backbone step, copies 21 MB of logits to the host and sits idle while the CPU samples the next tokens and sends them back. After: the sampler runs on the GPU and feeds the next backbone step directly, so steps run back to back; only the token ids go to the CPU and nothing waits for them." src="assets/decode-loop-light.svg?v=1" width="100%" />
  </picture>
</p>

- **A fused GPU sampler:** one kernel per (slot, codebook) row reads the ~4,100 raw logits once into registers, applies the repetition penalty, finds the top-k with an in-register radix select, applies the logit softcap only to the survivors (softcap is monotonic, so it can't change which ones survive), and runs temperature, softmax, top-p, min-p and the multinomial draw. The random draws still come from each slot's own seeded generator.
- **One step ahead:** the sampled frame is written straight into the next step's inputs, so the host launches step *t+1* before it reads step *t*'s tokens.
- **Fewer, larger backbone kernels:** at hundreds of slots a decode step is dozens of small kernels per layer, so the remaining gains come from removing round trips through memory. The attention-residual routing writes layer outputs once into fixed stacks and runs its softmax, weighted sum and the next RMS norm as one kernel; the gated-delta-net's short convolution, SiLU and history shift are one kernel; and the MoE expert matmuls stay on tensor cores up to 512 columns. `servers/ggml/patches/README.md` in `cpp/optimize.patch` lists each ggml-cuda patch.

The host round trips drop from half of the GPU's time to under 1%, and the GPU time per second of audio falls from 5.79 to **3.84 ms** (**261×**), already below `sglang-omni`'s 4.26 ms.

## 4. The vocoder on the GPU

The vocoder used to run in the gaps while the backbone waited on the host. With the gaps gone, it competes with the backbone directly and takes 57% of the GPU:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/step-2-dark.svg?v=4" />
    <source media="(prefers-color-scheme: light)" srcset="assets/step-2-light.svg?v=4" />
    <img alt="With the decode loop on the GPU: 3.84 ms of L4 GPU time per second of audio, 261x real time. Backbone 43%, Vocoder 57%, Host-GPU copies 0.1%, GPU idle 0.2%. Target: Vocoder." src="assets/step-2-light.svg?v=4" width="100%" />
  </picture>
</p>

Until now the ZAC decoder ran as an F32 ggml graph per chunk of frames, copying each chunk's output to the host to finish the waveform there (overlap-add, band mixer, 44,160 → 44,100 Hz resampler). The new vocoder decodes the whole passage on the device and copies down only the finished audio:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/vocoder-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/vocoder-light.svg?v=1" />
    <img alt="The vocoder before and after. Before: the GPU decodes a passage chunk by chunk and copies every chunk to the host, where the CPU runs the overlap-add and the resampler. After: decoder, inverse STFT, overlap-add and resampler all run on the GPU for the whole passage, and the host receives only the finished audio, once." src="assets/vocoder-light.svg?v=1" width="100%" />
  </picture>
</p>

- **F16 on tensor cores:** activations are F16 with an F32 residual stream, so the decoder's matmuls run on tensor cores. Residual adds, norms, GELU and the ConvNeXt depthwise convolution are fused kernels.
- **The waveform on the GPU:** the iSTFT is an F16 DFT matmul with F32 accumulation, followed by overlap-add, the window-envelope division, the band mixer and the resampler. Chunks of up to 64 frames are replayed as CUDA graphs, and the host waits once per passage (`zac-gpu-head.cu`).
- **Two vocoder streams** share one read-only copy of the weights and decode finished passages alongside the next backbone step; more streams starve the backbone's prefill. With the vocoder off the host, the backbone keeps **256 slots** fed instead of 128.

The GPU time per second of audio falls from 3.84 to **2.75 ms** (**364×**).

## 5. Summary

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/summary-dark.svg?v=3" />
    <source media="(prefers-color-scheme: light)" srcset="assets/summary-light.svg?v=3" />
    <img alt="L4 GPU time per second of audio after each step: 0, Baseline: Zyphra zonos3-server: 39 ms, 25.9x real time; 1, Continuous batching: 5.79 ms, 173x real time; 2, Decode loop on the GPU: 3.84 ms, 261x real time; 3, Vocoder on the GPU: 2.75 ms, 364x real time. The baseline bar is off the scale. sglang-omni for reference: 4.26 ms. Segments: backbone, vocoder, host-GPU copies, GPU idle." src="assets/summary-light.svg?v=3" width="100%" />
  </picture>
</p>

Each step removed the largest block left by the one before it: the idle GPU, then the host round trips, then the vocoder's share. The backbone and the vocoder now split the GPU roughly evenly and the GPU is idle less than 1% of the time. What's left is hard to shrink without quantization: the largest backbone kernel, the gated-delta-net recurrence, already runs at 87% of the L4's DRAM bandwidth, and the vocoder's time is mostly tensor-core matmuls. Both tiers keep the unquantized F16 backbone and F16 KV cache, and Whisper word error rate, WavLM speaker similarity and UTMOS stay within run-to-run noise of `sglang-omni` (`keep2`: 3.76% vs. 3.63% WER, 97.10 vs. 97.02 similarity, 4.42 vs. 4.44 UTMOS).

<sub>Steps 1–3 were rebuilt from this repository's history and run back to back on the 16.5 h book (5,558 passages, narrator `rupert`) in one Modal L4 container; their totals are scaled so the last step matches the 363.7× headline run. The baseline is Zyphra's unmodified `zonos3-server` (commit `a50e141`) on the book's first 62 passages, measured separately. Stage shares come from a Nsight Systems trace of each step: GPU activities that overlap share each instant equally, and host-device copies only count while no kernel is running.</sub>

## Quickstart

Write one passage per line, with an `id` that names its output file and optional `seed` and per-passage hidden-space `controls`:

```jsonl
{"id": "ch01-0001", "input": "It was a bright cold day in April, and the clocks were striking thirteen.", "seed": 42}
{"id": "ch01-0002", "input": "\"Don't open that door!\" he whispered.\ue003 \"Every light in the harbor just went out.\"", "seed": 43, "controls": {"expressive.expressive": 3.0, "delivery.conversational": 2.0}}
```

Then run the prebuilt CUDA image (RTX 30xx/40xx/50xx, L4, A100, H100; weights, `steer.gguf`, and all 27 voices bundled):

```bash
# Default: F16 backbone + full 80-layer ZAC decoder (135x RT on L4)
docker run --rm --gpus all -v "$(pwd)/work:/work" \
  ghcr.io/hectorrguez/zonos3-batch:latest --voice cillian --out-dir out requests.jsonl

# Faster tier: F16 backbone + Zyphra's pruned 10-layer keep2 decoder (364x RT on L4)
docker run --rm --gpus all -v "$(pwd)/work:/work" \
  ghcr.io/hectorrguez/zonos3-batch:keep2 --voice cillian --out-dir out requests.jsonl
```

Each passage is written to `out/<id>.wav` (44.1 kHz mono), and a JSON line is printed on stdout as soon as it finishes, so a caller can package audio while later passages are still synthesizing:

```jsonl
{"id": "ch01-0001", "path": "out/ch01-0001.wav", "audio_s": 4.92, "samples": 216972, "sha256": "…"}
{"done": true, "stopped": false, "passages": 2, …}
```

- **From Python:** `pip install git+https://github.com/HectorRguez/zonos3-batch` gives a small wrapper around the binary:

  ```python
  from zonos3_batch import Engine

  stats = Engine(
      "cillian",
      controls={"expressive.expressive": 3.0, "delivery.conversational": 2.0},
  ).run(
      [{"id": "0001", "input": "Hello there.", "seed": 7}],
      "out",
      on_result=lambda r: print(r["path"], r["audio_s"]),
  )
  ```

- **On Modal (serverless L4):** [`examples/modal_run.py`](examples/modal_run.py) runs a copy-paste batch job on an NVIDIA L4 in ~10 s:

  ```bash
  pip install modal && modal setup
  modal run examples/modal_run.py --voice cillian --variant keep2
  ```

- **Standalone binary & pre-converted GGUFs:** Download `zonos3-batch-linux-x86_64.tar.gz` from [GitHub Releases](https://github.com/HectorRguez/zonos3-batch/releases) (already bundles `steer.gguf` and all 27 `voices/`) and pull the pre-converted F16 backbone and pre-packed ZAC decoder from [`HectorRguez/ZONOS3-Mini-Batch-GGUF`](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF):

  ```bash
  hf download HectorRguez/ZONOS3-Mini-Batch-GGUF backbone-f16.gguf zac-keep2.gguf --local-dir ./models
  ./zonos3-batch --model ./models/backbone-f16.gguf --zac ./models/zac-keep2.gguf \
    --voice cillian --out-dir out requests.jsonl
  ```

- **For coding agents:** [`skills/zonos3-batch/SKILL.md`](skills/zonos3-batch/SKILL.md) packages the CLI/JSONL contract, voices, and safe steering doses for agentic workflows.

## Steering and voices

**Hidden-space steering (`steer.gguf`):** All 39 reference-mode directions from Zyphra's `studio_mect60k_x10` bundle (`expressive.expressive`, `delivery.conversational`, `delivery.whisper`, `delivery.loud`, `delivery.tempo`, `delivery.pitch`, `disfluency.disfluent`, 7 `mood.*` axes, 23 `emotions.*`, `emphasis_nv_nodur.emphasis`, and `mandarin_hidden.cmn`) act on `L9.attn` (source 19; Mandarin source 15) during generated frames only. Reference and text rows are never steered, so the shared voice prefix KV cache stays 100% intact, and batches without active controls pay zero steering overhead.

- Set defaults per process with `--controls '{"expressive.expressive": 3.0, "delivery.conversational": 2.0}'` (or `--control id=dose`), and override or cancel (`0`) per passage via `"controls"` in `requests.jsonl`.
- **Steer then hold** is enabled by default via the bundled `steer_release` schedule (full dose for 4 s, linear ramp over 1 s to `0.35×` hold; `delivery.tempo` and `delivery.whisper` stay constant) so long audiobook passages never climb in pitch or loudness. Override per process or per passage with `steer_hold`, `steer_onset_seconds`, and `steer_ramp_seconds` (`1.0` = constant).
- Process-level pacing can also be conditioned via `--speaking-rate <bytes/s>` or `--condition-buckets`, and explicit pauses can be placed after punctuation with `\ue003` (0.25 s), `\ue004` (0.5 s), `\ue005` (1.0 s), and `\ue006` (2.0 s).

**27 built-in voices (10 languages):**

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
