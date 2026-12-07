#!/usr/bin/env python3
"""Run all showcase groups from `samples/manifest.json` through `zonos3-batch` (local binary or Docker).

Groups clips by (decoder, voice) so each process encodes one narrator voice once, then optionally invokes
`samples/render_cards.py` to build the 720x110 captioned waveform MP4 cards and HF WAV/MP3 exports.

Examples:
    # Inside a GPU container / Modal image that has both zac-full.gguf and zac-keep2.gguf:
    python3 samples/synthesize.py --raw-dir samples/raw --out-dir samples/out

    # On a CUDA host via Docker images:
    python3 samples/synthesize.py --docker --image ghcr.io/hectorrguez/zonos3-batch --raw-dir samples/raw --out-dir samples/out
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthesize all clips in samples/manifest.json.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parent / "manifest.json",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("samples/raw"), help="Where raw <id>.wav files go")
    parser.add_argument("--out-dir", type=Path, default=None, help="If set, run render_cards.py into this dir")
    parser.add_argument("--docker", action="store_true", help="Invoke via `docker run --gpus all`")
    parser.add_argument("--image", default="ghcr.io/hectorrguez/zonos3-batch", help="Docker image repository")
    parser.add_argument("--binary", default=os.environ.get("ZONOS3_BATCH_BIN", "zonos3-batch"))
    parser.add_argument("--zac-full", default="/models/gguf/zac-full.gguf")
    parser.add_argument("--zac-keep2", default="/models/gguf/zac-keep2.gguf")
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for clip in manifest["clips"]:
        grouped[(clip["decoder"], clip["voice"])].append(clip)

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    run_metrics: list[dict] = []
    for (decoder, voice), clips in grouped.items():
        with tempfile.TemporaryDirectory(prefix=f"z3-{decoder}-{voice}-") as tmp_s:
            tmp = Path(tmp_s)
            req_path = tmp / "requests.jsonl"
            with req_path.open("w", encoding="utf-8") as f:
                for clip in clips:
                    row: dict = {"id": clip["id"], "input": clip["input"], "seed": clip["seed"]}
                    if clip.get("controls"):
                        row["controls"] = clip["controls"]
                    if clip.get("control_spans"):
                        row["control_spans"] = clip["control_spans"]
                    for k in ("steer_hold", "steer_onset_seconds", "steer_ramp_seconds"):
                        if k in clip and clip[k] is not None:
                            row[k] = clip[k]
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            if args.docker:
                tag = "keep2" if decoder == "keep2" else "full"
                work = args.raw_dir.resolve()
                # Copy requests inside mounted work dir so the container can read it
                mounted_req = work / f".req-{decoder}-{voice}.jsonl"
                mounted_req.write_text(req_path.read_text(encoding="utf-8"), encoding="utf-8")
                cmd = [
                    "docker",
                    "run",
                    "--rm",
                    "--gpus",
                    "all",
                    "-v",
                    f"{work}:/work",
                    f"{args.image}:{tag}",
                    "--voice",
                    voice,
                    "--out-dir",
                    "/work",
                    f"/work/{mounted_req.name}",
                ]
                try:
                    print(f"==> [{decoder}] voice={voice} ({len(clips)} clips)", flush=True)
                    proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
                finally:
                    mounted_req.unlink(missing_ok=True)
            else:
                zac_path = args.zac_keep2 if decoder == "keep2" else args.zac_full
                cmd = [
                    args.binary,
                    "--voice",
                    voice,
                    "--zac",
                    zac_path,
                    "--out-dir",
                    str(args.raw_dir),
                    str(req_path),
                ]
                print(f"==> [{decoder}] voice={voice} ({len(clips)} clips)", flush=True)
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)

            results: list[dict] = []
            stats: dict = {}
            for line in proc.stdout.splitlines():
                if not line.startswith("{"):
                    continue
                msg = json.loads(line)
                if msg.get("done"):
                    stats = msg
                else:
                    results.append(msg)
            run_metrics.append({"decoder": decoder, "voice": voice, "clips": results, "stats": stats})

    (args.raw_dir / "metrics.json").write_text(json.dumps({"runs": run_metrics}, indent=2) + "\n", encoding="utf-8")

    if args.out_dir is not None:
        render_script = Path(__file__).resolve().parent / "render_cards.py"
        subprocess.run(
            [
                sys.executable,
                str(render_script),
                "--manifest",
                str(args.manifest),
                "--wav-dir",
                str(args.raw_dir),
                "--out-dir",
                str(args.out_dir),
            ],
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
