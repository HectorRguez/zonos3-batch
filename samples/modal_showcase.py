"""Modal L4 Phase-2 helper: synthesize all 9 showcase clips, render MP4/WAV/MP3 cards, and optionally push GGUFs + showcase to Hugging Face.

Runs directly against prebuilt GHCR images (no local Docker or nvcc needed on macOS).

Examples:
    # 1. Synthesize all 9 clips on L4s + render 720x110 cards with Ubuntu ffmpeg/DejaVuSans, save locally to samples/out/showcase/:
    modal run samples/modal_showcase.py

    # 2. Test against feature-branch CI image tags before merging to main:
    ZONOS3_FULL_TAG=sha-c9e4cb5 ZONOS3_KEEP2_TAG=sha-c9e4cb5-keep2 modal run samples/modal_showcase.py

    # 3. Synthesize, save locally, AND push all 4 GGUFs (backbone-f16, zac-full, zac-keep2, rebuilt steer.gguf) + showcase/
    #    directly from Modal's datacenter network to HectorRguez/ZONOS3-Mini-Batch-GGUF (stays private unless --make-public):
    modal run samples/modal_showcase.py --push-hf
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import modal

IMAGE_REPO = os.environ.get("ZONOS3_IMAGE_REPO", "ghcr.io/hectorrguez/zonos3-batch")
FULL_TAG = os.environ.get("ZONOS3_FULL_TAG", "full")
KEEP2_TAG = os.environ.get("ZONOS3_KEEP2_TAG", "keep2")
DEFAULT_HF_REPO = "HectorRguez/ZONOS3-Mini-Batch-GGUF"

app = modal.App("zonos3-batch-showcase")

FULL_IMAGE = (
    modal.Image.from_registry(f"{IMAGE_REPO}:{FULL_TAG}", add_python="3.12")
    .dockerfile_commands(["USER root"])
    .apt_install("ffmpeg", "fonts-dejavu-core")
    .pip_install("huggingface_hub>=0.25")
)

KEEP2_IMAGE = (
    modal.Image.from_registry(f"{IMAGE_REPO}:{KEEP2_TAG}", add_python="3.12")
    .dockerfile_commands(["USER root"])
    .pip_install("huggingface_hub>=0.25")
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt_size(num_bytes: int) -> str:
    if num_bytes >= 1 << 30:
        return f"{num_bytes / (1 << 30):.2f} GB"
    return f"{num_bytes / (1 << 20):.1f} MB"


def _verify_steer_release(steer_path: Path) -> None:
    data = steer_path.read_bytes()
    if b"zonos3_steer.steer_release" not in data:
        raise RuntimeError(
            f"{steer_path} does not contain zonos3_steer.steer_release metadata; "
            "ensure the image was built from the updated Dockerfile."
        )


def _strip_staging_banner(readme: str) -> str:
    return re.sub(
        r"\n?<!-- STAGING_BANNER_START -->.*?<!-- STAGING_BANNER_END -->\n?",
        "\n",
        readme,
        flags=re.DOTALL,
    )


def _update_files_table(readme: str, gguf_meta: dict[str, tuple[str, str]]) -> str:
    descriptions = {
        "backbone-f16.gguf": (
            "Unquantized F16 GGUF conversion of `Zyphra/ZONOS3-Mini` (`lm/zonos3_mini`) with official pause, "
            "start, and phoneme text rows (`pause_tokens_s5000.pt`) appended (bit-for-bit identical on plain text)."
        ),
        "zac-full.gguf": (
            "Pre-packed 80-layer ZAC audio decoder (`zonos3-prepack`: MAT weights pre-converted F32→F16 on disk "
            "for zero cold-start CPU conversion)."
        ),
        "zac-keep2.gguf": "Pre-packed pruned 10-layer ZAC audio decoder (`keep2` tier — 364× RT on NVIDIA L4).",
        "steer.gguf": (
            "Official `studio_mect60k_x10` steering bundle built from commit `a50e141` (39 reference-mode "
            "hidden-space directions on `L9.attn` / source 19 + Mandarin source 15) with calibrated "
            "`steer_release` defaults (`onset 4 s, ramp 1 s, hold 0.35`)."
        ),
    }
    rows = [
        "| Path | Size | SHA-256 (prefix) | Description |",
        "|---|---:|---|---|",
    ]
    for name in ("backbone-f16.gguf", "zac-full.gguf", "zac-keep2.gguf", "steer.gguf"):
        size_s, digest = gguf_meta.get(name, ("—", "—"))
        short_sha = f"`{digest[:12]}`" if digest != "—" else "—"
        rows.append(f"| `{name}` | {size_s} | {short_sha} | {descriptions[name]} |")
    rows.extend(
        [
            "| `voices/` | 0.3 MB | — | All 27 pre-encoded official Zyphra `.codes.npy` reference voices across 10 languages + `voices.json` registry (only `.codes.npy` files used by `zonos3-batch` are included). |",
            "| `showcase/` | — | — | Lossless 44.1 kHz WAVs (`audio/`), 192 kbps MP3 previews (`mp3/`), 720×110 captioned waveform MP4 cards (`cards/`), `manifest.json`, `requests.jsonl`, `metadata.jsonl`, and L4 metrics (`metrics.json`, `metrics/l4_benchmarks.json`). |",
        ]
    )
    table = "<!-- FILES_TABLE_START -->\n" + "\n".join(rows) + "\n<!-- FILES_TABLE_END -->"
    return re.sub(
        r"<!-- FILES_TABLE_START -->.*?<!-- FILES_TABLE_END -->",
        table,
        readme,
        flags=re.DOTALL,
    )


def _synth_decoder_group(manifest_json: str, decoder: str) -> tuple[dict[str, bytes], list[dict]]:
    manifest = json.loads(manifest_json)
    by_voice: dict[str, list[dict]] = defaultdict(list)
    for clip in manifest["clips"]:
        if clip["decoder"] == decoder:
            by_voice[clip["voice"]].append(clip)

    wavs: dict[str, bytes] = {}
    runs: list[dict] = []
    with tempfile.TemporaryDirectory(prefix=f"z3-showcase-{decoder}-") as tmp_s:
        tmp = Path(tmp_s)
        for voice, clips in by_voice.items():
            req_path = tmp / f"{voice}.jsonl"
            out_dir = tmp / f"out-{voice}"
            out_dir.mkdir(parents=True, exist_ok=True)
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

            cmd = ["zonos3-batch", "--voice", voice, "--out-dir", str(out_dir), str(req_path)]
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
                    p = Path(msg["path"])
                    wavs[p.name] = p.read_bytes()
            runs.append({"decoder": decoder, "voice": voice, "clips": results, "stats": stats})
    return wavs, runs


@app.function(gpu="L4", image=FULL_IMAGE, timeout=600)
def synthesize_full_clips(manifest_json: str) -> tuple[dict[str, bytes], list[dict]]:
    return _synth_decoder_group(manifest_json, "full")


@app.function(gpu="L4", image=KEEP2_IMAGE, timeout=600)
def synthesize_keep2_clips(manifest_json: str) -> tuple[dict[str, bytes], list[dict]]:
    return _synth_decoder_group(manifest_json, "keep2")


@app.function(image=FULL_IMAGE, timeout=600)
def render_showcase_bundle(
    manifest_json: str,
    requests_jsonl: str,
    render_script_src: str,
    raw_wavs: dict[str, bytes],
    metrics_json: str,
) -> dict[str, bytes]:
    with tempfile.TemporaryDirectory(prefix="z3-render-") as tmp_s:
        tmp = Path(tmp_s)
        samples_dir = tmp / "samples"
        raw_dir = tmp / "raw"
        out_dir = tmp / "out"
        samples_dir.mkdir()
        raw_dir.mkdir()

        manifest_path = samples_dir / "manifest.json"
        manifest_path.write_text(manifest_json, encoding="utf-8")
        (samples_dir / "requests.jsonl").write_text(requests_jsonl, encoding="utf-8")
        render_script = samples_dir / "render_cards.py"
        render_script.write_text(render_script_src, encoding="utf-8")

        for name, data in raw_wavs.items():
            (raw_dir / name).write_bytes(data)
        (raw_dir / "metrics.json").write_text(metrics_json, encoding="utf-8")

        subprocess.run(
            [
                "python3",
                str(render_script),
                "--manifest",
                str(manifest_path),
                "--wav-dir",
                str(raw_dir),
                "--out-dir",
                str(out_dir),
            ],
            check=True,
        )

        showcase_dir = out_dir / "showcase"
        bundle: dict[str, bytes] = {}
        for path in sorted(showcase_dir.rglob("*")):
            if path.is_file():
                bundle[path.relative_to(showcase_dir).as_posix()] = path.read_bytes()
        return bundle


@app.function(image=KEEP2_IMAGE, timeout=900)
def upload_keep2_gguf(repo_id: str, hf_token: str) -> tuple[str, str]:
    from huggingface_hub import CommitOperationAdd, HfApi

    zac_keep2 = Path("/models/gguf/zac-keep2.gguf")
    if not zac_keep2.is_file():
        raise FileNotFoundError(f"Missing {zac_keep2} in keep2 image")
    size_s = _fmt_size(zac_keep2.stat().st_size)
    digest = _sha256_file(zac_keep2)
    api = HfApi(token=hf_token)
    api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=[CommitOperationAdd(path_in_repo="zac-keep2.gguf", path_or_fileobj=str(zac_keep2))],
        commit_message="Upload pre-packed zac-keep2.gguf",
    )
    return size_s, digest


@app.function(image=FULL_IMAGE, timeout=1800)
def upload_full_ggufs_and_showcase(
    repo_id: str,
    hf_token: str,
    keep2_meta: tuple[str, str],
    showcase_files: dict[str, bytes],
    readme_template: str,
    make_public: bool,
) -> dict:
    from huggingface_hub import CommitOperationAdd, HfApi

    models_dir = Path("/models/gguf")
    steer_path = models_dir / "steer.gguf"
    _verify_steer_release(steer_path)

    gguf_meta: dict[str, tuple[str, str]] = {"zac-keep2.gguf": keep2_meta}
    ops: list[CommitOperationAdd] = []
    for name in ("backbone-f16.gguf", "zac-full.gguf", "steer.gguf"):
        p = models_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing {p} in full image")
        gguf_meta[name] = (_fmt_size(p.stat().st_size), _sha256_file(p))
        ops.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(p)))

    for rel, data in sorted(showcase_files.items()):
        ops.append(CommitOperationAdd(path_in_repo=f"showcase/{rel}", path_or_fileobj=data))

    readme = _update_files_table(_strip_staging_banner(readme_template), gguf_meta)
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme.encode("utf-8")))

    api = HfApi(token=hf_token)
    commit_info = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message="Upload pre-converted GGUF weights, steer.gguf (with steer_release), and L4 showcase",
    )
    if make_public:
        api.update_repo_visibility(repo_id=repo_id, repo_type="model", private=False)
    repo_info = api.repo_info(repo_id=repo_id, repo_type="model")
    return {
        "commit_url": commit_info.commit_url,
        "private": repo_info.private,
        "gguf_meta": gguf_meta,
        "showcase_file_count": len(showcase_files),
    }


def _resolve_hf_token() -> str:
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    cache_token = Path.home() / ".cache" / "huggingface" / "token"
    if cache_token.is_file():
        token = cache_token.read_text(encoding="utf-8").strip()
        if token:
            return token
    raise RuntimeError(
        "No Hugging Face token found. Set HF_TOKEN in your environment or run `hf auth login` first."
    )


@app.local_entrypoint()
def main(
    raw_dir: str = "samples/raw",
    out_dir: str = "samples/out",
    push_hf: bool = False,
    hf_repo: str = DEFAULT_HF_REPO,
    make_public: bool = False,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = repo_root / "samples" / "manifest.json"
    requests_path = repo_root / "samples" / "requests.jsonl"
    render_script_path = repo_root / "samples" / "render_cards.py"
    hf_readme_path = repo_root / "hf" / "ZONOS3-Mini-Batch-GGUF" / "README.md"

    manifest_json = manifest_path.read_text(encoding="utf-8")
    requests_jsonl = requests_path.read_text(encoding="utf-8")
    render_script_src = render_script_path.read_text(encoding="utf-8")

    print(f"Synthesizing showcase clips in parallel on Modal L4 ({IMAGE_REPO}:{FULL_TAG} & :{KEEP2_TAG})...")
    full_call = synthesize_full_clips.spawn(manifest_json)
    keep2_call = synthesize_keep2_clips.spawn(manifest_json)
    full_wavs, full_runs = full_call.get()
    keep2_wavs, keep2_runs = keep2_call.get()

    all_raw_wavs = {**full_wavs, **keep2_wavs}
    metrics_json = json.dumps({"runs": [*full_runs, *keep2_runs]}, indent=2) + "\n"

    raw_dest = Path(raw_dir)
    raw_dest.mkdir(parents=True, exist_ok=True)
    for name, data in sorted(all_raw_wavs.items()):
        (raw_dest / name).write_bytes(data)
    (raw_dest / "metrics.json").write_text(metrics_json, encoding="utf-8")
    print(f"Saved {len(all_raw_wavs)} raw L4 WAVs + metrics.json to {raw_dest}/")

    print("Rendering 720x110 waveform MP4 cards + loudness-matched WAV/MP3 bundle on Modal...")
    showcase_files = render_showcase_bundle.remote(
        manifest_json, requests_jsonl, render_script_src, all_raw_wavs, metrics_json
    )

    showcase_dest = Path(out_dir) / "showcase"
    for rel, data in sorted(showcase_files.items()):
        target = showcase_dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    print(f"Saved {len(showcase_files)} showcase files to {showcase_dest}/")

    if push_hf:
        hf_token = _resolve_hf_token()
        readme_template = hf_readme_path.read_text(encoding="utf-8")
        print(f"Uploading zac-keep2.gguf from Modal to {hf_repo}...")
        keep2_meta = upload_keep2_gguf.remote(hf_repo, hf_token)
        print(f"Uploading backbone-f16.gguf, zac-full.gguf, steer.gguf, showcase/ & README.md to {hf_repo}...")
        result = upload_full_ggufs_and_showcase.remote(
            hf_repo, hf_token, keep2_meta, showcase_files, readme_template, make_public
        )
        print(
            f"Published to https://huggingface.co/{hf_repo} "
            f"(private={result['private']}, commit={result['commit_url']})"
        )
        for name, (sz, digest) in result["gguf_meta"].items():
            print(f"  {name}: {sz}  sha256={digest[:12]}")
