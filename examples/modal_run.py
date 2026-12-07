"""Minimal copy-paste Modal L4 batch synthesis example for zonos3-batch.

Setup:
    pip install modal
    modal setup

Quick demo (synthesizes 3 steered passages with Rupert on an L4 in ~10 s):
    modal run examples/modal_run.py

Custom JSONL batch:
    modal run examples/modal_run.py --voice cillian --variant keep2 --requests book.jsonl --out-dir out
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import modal

app = modal.App("zonos3-batch-demo")

FULL_IMAGE = modal.Image.from_registry(
    "ghcr.io/hectorrguez/zonos3-batch:full",
    add_python="3.12",
)
KEEP2_IMAGE = modal.Image.from_registry(
    "ghcr.io/hectorrguez/zonos3-batch:keep2",
    add_python="3.12",
)

DEMO_REQUESTS = [
    {
        "id": "01-neutral",
        "input": (
            "\"Wait — don't open that door!\" Thomas caught her wrist just shy of the brass handle. "
            "\"Every single light in the harbor went out five minutes ago.\""
        ),
        "seed": 42,
    },
    {
        "id": "02-steered",
        "input": (
            "\"Wait — don't open that door!\" Thomas caught her wrist just shy of the brass handle. "
            "\"Every single light in the harbor went out five minutes ago.\""
        ),
        "seed": 42,
        "controls": {"expressive.expressive": 3.0, "delivery.conversational": 2.0},
    },
    {
        "id": "03-whisper",
        "input": "Listen carefully. Stay behind the crates, and don't make a sound until the patrol boat passes.",
        "seed": 43,
        "controls": {"delivery.whisper": 1.5},
    },
]


def _run_batch(requests_jsonl: str, voice: str, extra_args: list[str]) -> tuple[dict, dict[str, bytes]]:
    with tempfile.TemporaryDirectory(prefix="zonos3-") as tmp:
        tmp_dir = Path(tmp)
        req_path = tmp_dir / "requests.jsonl"
        out_dir = tmp_dir / "out"
        req_path.write_text(requests_jsonl, encoding="utf-8")

        cmd = ["zonos3-batch", "--voice", voice, *extra_args, "--out-dir", str(out_dir), str(req_path)]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)

        stats: dict = {}
        wavs: dict[str, bytes] = {}
        for line in proc.stdout.splitlines():
            if not line.startswith("{"):
                continue
            msg = json.loads(line)
            if msg.get("done"):
                stats = msg
            else:
                wav_path = Path(msg["path"])
                wavs[wav_path.name] = wav_path.read_bytes()
        return stats, wavs


@app.function(gpu="L4", image=FULL_IMAGE, timeout=600)
def synthesize_full(requests_jsonl: str, voice: str, extra_args: list[str]) -> tuple[dict, dict[str, bytes]]:
    return _run_batch(requests_jsonl, voice, extra_args)


@app.function(gpu="L4", image=KEEP2_IMAGE, timeout=600)
def synthesize_keep2(requests_jsonl: str, voice: str, extra_args: list[str]) -> tuple[dict, dict[str, bytes]]:
    return _run_batch(requests_jsonl, voice, extra_args)


@app.local_entrypoint()
def main(
    voice: str = "rupert",
    variant: str = "keep2",
    requests: str = "",
    out_dir: str = "modal_out",
    controls: str = "",
    speaking_rate: float = 0.0,
) -> None:
    if requests:
        jsonl = Path(requests).read_text(encoding="utf-8")
    else:
        jsonl = "\n".join(json.dumps(r, ensure_ascii=False) for r in DEMO_REQUESTS) + "\n"

    extra_args: list[str] = []
    if controls:
        extra_args += ["--controls", controls]
    if speaking_rate > 0:
        extra_args += ["--speaking-rate", str(speaking_rate)]

    fn = synthesize_keep2 if variant == "keep2" else synthesize_full
    stats, wavs = fn.remote(jsonl, voice, extra_args)

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in sorted(wavs.items()):
        (dest / name).write_bytes(data)

    print(
        f"Wrote {len(wavs)} WAVs to {dest}/ "
        f"({stats.get('audio_s', 0):.1f}s audio in {stats.get('synth_s', 0):.2f}s synth, "
        f"{stats.get('rt_x', 0):.1f}x RT, boot={stats.get('boot_s', 0):.2f}s)"
    )
