# zonos3-batch

Zyphra's `zonos3-server` synthesizes at 26× real time; their high-throughput option, [sglang-omni](https://github.com/sgl-project/sglang-omni), takes 3–4 minutes to cold-start a ~19 GB image.

`zonos3-batch` beats `sglang-omni`'s throughput without the cold start, for offline jobs where one narrator reads every passage: audiobooks, courses, long articles, synthetic speech datasets.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=14" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=14" />
    <img alt="Time to synthesize a 16.5-hour book on an NVIDIA L4, warm (model loaded) and cold (boot included): Zyphra zonos3-server 38 m 13 s (off the scale); sglang-omni full 10 m 00 s warm, 13 m 55 s cold; zonos3-batch full 7 m 20 s warm, 7 m 28 s cold; sglang-omni keep2 4 m 13 s warm, 7 m 34 s cold; zonos3-batch keep2 2 m 43 s warm, 2 m 51 s cold." src="assets/gpu-benchmarks-light.svg?v=14" width="100%" />
  </picture>
</p>

<sub>NVIDIA L4, F16 weights, same book and narrator. Cold adds the boot, from container start to the model being ready.</sub>

## Samples

https://github.com/user-attachments/assets/267adb47-9e8e-42c6-95c3-030abf9d2206

https://github.com/user-attachments/assets/d6d8759a-6a3d-4f46-9085-9fec5e682c44

https://github.com/user-attachments/assets/f91db673-5437-42fd-84fc-afd0305b1588

https://github.com/user-attachments/assets/6a38be51-f275-4004-a794-0754f42158c2

https://github.com/user-attachments/assets/8cfd7f6a-5b19-4cdf-a31f-9362f836eab8

## Quickstart

Write one passage per line, with an `id` that names its output file, an optional `seed`, and optional style `controls`:

```jsonl
{"id": "ch01-0001", "input": "It was a bright cold day in April, and the clocks were striking thirteen.", "seed": 42}
{"id": "ch01-0002", "input": "\"Don't open that door!\" he whispered.", "seed": 43, "controls": {"expressive.expressive": 3.0, "delivery.conversational": 2.0}}
```

Then run the prebuilt CUDA image (RTX 30xx/40xx/50xx, L4, A100, H100; weights and Zyphra's voices in [`voices.json`](voices.json) bundled):

```bash
# Default: F16 backbone + full 80-layer ZAC decoder
docker run --rm --gpus all -v "$(pwd):/work" \
  ghcr.io/hectorrguez/zonos3-batch:latest --voice rupert --out-dir out requests.jsonl

# Faster tier: F16 backbone + Zyphra's pruned 10-layer keep2 decoder
docker run --rm --gpus all -v "$(pwd):/work" \
  ghcr.io/hectorrguez/zonos3-batch:keep2 --voice rupert --out-dir out requests.jsonl
```

Each passage is written to `out/<id>.wav` (44.1 kHz mono), and a JSON line is printed on stdout as soon as it finishes:

```jsonl
{"id": "ch01-0001", "path": "out/ch01-0001.wav", "audio_s": 4.92, "samples": 216972, "sha256": "…"}
{"done": true, "stopped": false, "passages": 2, …}
```

- **From Python:** `pip install git+https://github.com/HectorRguez/zonos3-batch` gives a small wrapper around the binary:

  ```python
  from zonos3_batch import Engine

  stats = Engine(
      "rupert",
      controls={"expressive.expressive": 3.0, "delivery.conversational": 2.0},
  ).run(
      [{"id": "0001", "input": "Hello there."}],
      "out",
      on_result=lambda r: print(r["path"], r["audio_s"]),
  )
  ```

- **Standalone Linux x86_64 binary (no Docker):** download `zonos3-batch-linux-x86_64.tar.gz` from [GitHub Releases](https://github.com/HectorRguez/zonos3-batch/releases) and fetch the pre-converted GGUFs from [`HectorRguez/ZONOS3-Mini-Batch-GGUF`](https://huggingface.co/HectorRguez/ZONOS3-Mini-Batch-GGUF):

  ```bash
  hf download HectorRguez/ZONOS3-Mini-Batch-GGUF backbone-f16.gguf zac-full.gguf --local-dir ./models
  ./zonos3-batch --voice rupert --out-dir out requests.jsonl
  ```

## Architecture

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=2" />
    <img alt="Pipeline: passages are read from a JSONL file, one per line; on the GPU the backbone language model and the sampler run a decode loop over up to 256 passages at once, conditioned on a narrator voice encoded once, and the vocoder turns the tokens into 44.1 kHz audio; back on the CPU each passage is mastered and written to its own WAV file as soon as it finishes." src="assets/architecture-light.svg?v=2" width="100%" />
  </picture>
</p>

Passages come in as a JSONL file and leave as WAV files. The narrator voice is encoded once. Each decode step of ZONOS3-Mini's backbone advances up to 256 passages by one frame, 1/15 s of audio, and the sampler picks that frame's 10 codebook tokens. When a passage finishes, the ZAC vocoder turns its tokens into a 44.1 kHz waveform (`keep2` is Zyphra's pruned 10-layer decoder, `full` the original 80-layer one), which is mastered on the CPU and written to its own WAV file.

## Continuous batching

The starting point is Zyphra's `zonos3-server`: 26× real time, with the GPU idle 41% of the time.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/step-0-dark.svg?v=5" />
    <source media="(prefers-color-scheme: light)" srcset="assets/step-0-light.svg?v=5" />
    <img alt="Baseline, Zyphra zonos3-server: 39 ms of L4 GPU time per second of audio, 25.9x real time. Backbone 48%, Vocoder 10%, Host-GPU copies 1%, GPU idle 41%." src="assets/step-0-light.svg?v=5" width="100%" />
  </picture>
</p>

A few passages at a time can't fill an L4. Each decode step reads all of the backbone's weights out of GPU memory to advance each passage by one frame, in dozens of tiny kernels with the host in between. Keeping hundreds of passages in flight amortizes every weight read across all of them.

Fixed batches stall on books because short dialogue finishes long before dense paragraphs. With [continuous batching](https://www.usenix.org/conference/osdi22/presentation/yu), finished slots are evicted and refilled immediately so the batch stays full.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/batching-timeline-dark.svg?v=3" />
    <source media="(prefers-color-scheme: light)" srcset="assets/batching-timeline-light.svg?v=3" />
    <img alt="Timeline comparing fixed batches and continuous batching" src="assets/batching-timeline-light.svg?v=3" width="100%" />
  </picture>
</p>

Because every passage shares one narrator voice, the voice prompt's [KV cache](https://huggingface.co/docs/transformers/kv_cache) is computed once on the GPU and reused by every slot, which cuts prefill by 3.1×.

With 128 continuously batched slots, the GPU time per second of audio falls from 39 to **5.79 ms** and the book synthesizes at **173×** real time.

## The decode loop on the GPU

After batching, half of the GPU's time goes to round trips through the host:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/step-1-dark.svg?v=5" />
    <source media="(prefers-color-scheme: light)" srcset="assets/step-1-light.svg?v=5" />
    <img alt="With continuous batching: 5.79 ms of L4 GPU time per second of audio, 173x real time. Backbone 27%, Vocoder 22%, Host-GPU copies 32%, GPU idle 18%. Target: Host-GPU copies and GPU idle." src="assets/step-1-light.svg?v=5" width="100%" />
  </picture>
</p>

Every decode step copies each slot's ~41,000 logits to the host (about 21 MB at 128 slots), and the backbone can't start the next step until the CPU has sampled from them and sent the tokens back. The fix keeps the whole decode loop on the device:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/decode-loop-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/decode-loop-light.svg?v=1" />
    <img alt="One decode step before and after. Before: the GPU runs a backbone step, copies 21 MB of logits to the host and sits idle while the CPU samples the next tokens and sends them back. After: the sampler runs on the GPU and feeds the next backbone step directly, so steps run back to back; only the token ids go to the CPU and nothing waits for them." src="assets/decode-loop-light.svg?v=1" width="100%" />
  </picture>
</p>

- **A fused GPU sampler:** one kernel per (slot, codebook) row runs the whole sampling chain, from repetition penalty to the multinomial draw.
- **One step ahead:** the sampled frame is written straight into the next step's inputs, so the host launches step *t+1* before it reads step *t*'s tokens.
- **Fewer, larger backbone kernels:** each layer's dozens of small kernels are fused into a few.

The GPU time per second of audio falls from 5.79 to **3.84 ms** (**261×**), already below `sglang-omni`'s 4.26 ms.

## The vocoder on the GPU

The vocoder used to run in the gaps while the backbone waited on the host. With the gaps gone, it competes with the backbone directly and takes 57% of the GPU:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/step-2-dark.svg?v=4" />
    <source media="(prefers-color-scheme: light)" srcset="assets/step-2-light.svg?v=4" />
    <img alt="With the decode loop on the GPU: 3.84 ms of L4 GPU time per second of audio, 261x real time. Backbone 43%, Vocoder 57%, Host-GPU copies 0.1%, GPU idle 0.2%. Target: Vocoder." src="assets/step-2-light.svg?v=4" width="100%" />
  </picture>
</p>

The ZAC decoder ran chunk by chunk and finished each waveform on the host. The new vocoder decodes the whole passage on the GPU and copies down only the finished audio:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/vocoder-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/vocoder-light.svg?v=1" />
    <img alt="The vocoder before and after. Before: the GPU decodes a passage chunk by chunk and copies every chunk to the host, where the CPU runs the overlap-add and the resampler. After: decoder, inverse STFT, overlap-add and resampler all run on the GPU for the whole passage, and the host receives only the finished audio, once." src="assets/vocoder-light.svg?v=1" width="100%" />
  </picture>
</p>

- **F16 on tensor cores:** the decoder's matmuls, the inverse STFT and the resampler all run as GPU kernels, and the host waits once per passage.
- **Two vocoder streams** share one read-only copy of the weights and decode finished passages alongside the next backbone step; more streams starve the backbone's prefill. With the vocoder off the host, the backbone keeps 256 slots fed instead of 128.

The GPU time per second of audio falls from 3.84 to **2.75 ms** (**364×**).
