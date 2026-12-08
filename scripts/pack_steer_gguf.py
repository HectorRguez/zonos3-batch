#!/usr/bin/env python3
"""Pack a Zyphra ZONOS3-Mini steering bundle JSON + .npy direction vectors into steer.gguf without PyTorch.

Mirrors `tools/convert_gguf.py steer` from Zyphra/ZONOS3-Mini (`a50e141`), using only `gguf` and `numpy`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from gguf import GGUFWriter

STEER_ARCH = "zonos3_steer"
RAW_SPACE = "raw"
HIDDEN_SPACE = "attnres_source"
SPACES = (RAW_SPACE, HIDDEN_SPACE)
AXIS_NAMES = ("valence", "arousal")


def _load_vector(path: Path, *, expected_dim: int, name: str) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(np.load(path), dtype=np.float32).reshape(-1))
    if arr.shape[0] != expected_dim:
        raise SystemExit(f"error: direction '{name}' has dim {arr.shape[0]}, expected {expected_dim} ({path})")
    if not np.all(np.isfinite(arr)):
        raise SystemExit(f"error: direction '{name}' has non-finite values ({path})")
    return arr


def pack_steer_bundle(bundle_path: Path, out_path: Path) -> None:
    spec = json.loads(bundle_path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or not isinstance(spec.get("sets"), dict) or not spec["sets"]:
        raise SystemExit(f"error: {bundle_path}: expected an object with a non-empty 'sets' mapping")
    if not isinstance(spec.get("ui", {}), dict):
        raise SystemExit(f"error: {bundle_path}: 'ui' must be an object")
    if not isinstance(spec.get("timing", {}), dict):
        raise SystemExit(f"error: {bundle_path}: 'timing' must be an object")

    bundle_name = str(spec.get("name") or bundle_path.stem)
    set_names: list[str] = []
    set_spaces: list[str] = []
    set_sources: list[int] = []
    set_calibrations: list[str] = []
    ids: list[str] = []
    kinds: list[str] = []
    vectors: list[np.ndarray] = []
    summary: list[tuple[str, str, int, int]] = []
    raw_dims: set[int] = set()
    hidden_dims: set[int] = set()

    for set_name, rel_dir in spec["sets"].items():
        if "." in set_name:
            raise SystemExit(f"error: {bundle_path}: set name {set_name!r} must not contain '.'")
        set_dir = (bundle_path.parent / rel_dir).resolve()
        manifest_path = set_dir / "manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"error: missing direction set manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        dim = int(manifest["dim"])
        space = str(manifest.get("space", RAW_SPACE))
        if space not in SPACES:
            raise SystemExit(f"error: direction space {space!r} not in {SPACES} ({manifest_path})")

        source_index = -1
        if space == HIDDEN_SPACE:
            source_index = int(manifest["source_index"])
            if source_index < 0:
                raise SystemExit(f"error: source_index must be >= 0, got {source_index} ({manifest_path})")
            hidden_dims.add(dim)
        else:
            raw_dims.add(dim)

        named: list[tuple[str, np.ndarray]] = []
        axes: list[tuple[str, np.ndarray]] = []
        for name, entry in manifest.get("directions", {}).items():
            vec = _load_vector(set_dir / entry["file"], expected_dim=dim, name=f"{set_name}.{name}")
            if str(entry.get("kind")) == "axis" or name in AXIS_NAMES:
                axes.append((name, vec))
            else:
                named.append((name, vec))
        if not named and not axes:
            raise SystemExit(f"error: {bundle_path}: set {set_name!r} has no directions")

        cal_path = set_dir / "calibration.json"
        set_names.append(set_name)
        set_spaces.append(space)
        set_sources.append(source_index)
        set_calibrations.append(cal_path.read_text(encoding="utf-8") if cal_path.is_file() else "")
        for kind, group in (("named", named), ("axis", axes)):
            for name, vec in group:
                ids.append(f"{set_name}.{name}")
                kinds.append(kind)
                vectors.append(vec)
        summary.append((set_name, space, source_index, len(named) + len(axes)))

    if len(raw_dims) > 1:
        raise SystemExit(f"error: raw sets disagree on the embedding dim: {sorted(raw_dims)}")
    if len(hidden_dims) > 1:
        raise SystemExit(f"error: hidden sets disagree on the hidden size: {sorted(hidden_dims)}")

    timing = spec.get("timing", {})
    unknown_timing = sorted(set(timing) - set(ids))
    if unknown_timing:
        raise SystemExit(f"error: timing for unknown directions: {unknown_timing}")
    for did, table in timing.items():
        ok = (
            isinstance(table, list)
            and len(table) > 0
            and all(
                isinstance(p, (list, tuple))
                and len(p) == 2
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in p)
                for p in table
            )
        )
        if not ok:
            raise SystemExit(f"error: timing['{did}'] must be a non-empty list of finite [dose, factor] pairs")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(out_path), STEER_ARCH)
    w.add_name(f"zonos3 steering bundle {bundle_name}")
    w.add_string(f"{STEER_ARCH}.name", bundle_name)
    w.add_uint32(f"{STEER_ARCH}.speaker_dim", next(iter(raw_dims), 0))
    w.add_uint32(f"{STEER_ARCH}.hidden_size", next(iter(hidden_dims), 0))
    w.add_array(f"{STEER_ARCH}.set.names", set_names)
    w.add_array(f"{STEER_ARCH}.set.spaces", set_spaces)
    w.add_array(f"{STEER_ARCH}.set.sources", set_sources)
    w.add_array(f"{STEER_ARCH}.set.calibrations", set_calibrations)
    w.add_array(f"{STEER_ARCH}.direction.ids", ids)
    w.add_array(f"{STEER_ARCH}.direction.kinds", kinds)
    w.add_string(f"{STEER_ARCH}.timing", json.dumps(timing))
    w.add_string(f"{STEER_ARCH}.ui", json.dumps(spec.get("ui", {}), ensure_ascii=False))
    w.add_string(
        f"{STEER_ARCH}.rate_extension",
        json.dumps(spec["rate_extension"]) if spec.get("rate_extension") else "",
    )
    w.add_string(
        f"{STEER_ARCH}.steer_release",
        json.dumps(spec["steer_release"]) if spec.get("steer_release") else "",
    )
    for i, vec in enumerate(vectors):
        w.add_tensor(f"steer.dir.{i}", vec)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    for set_name, space, source, n in summary:
        print(f"{set_name} {space} {source} {n}")
    n_raw = sum(n for _, sp, _, n in summary if sp == RAW_SPACE)
    print(f"wrote {out_path}: {len(set_names)} sets, {len(ids)} directions ({n_raw} raw, {len(ids) - n_raw} hidden)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack Zyphra ZONOS3-Mini steering bundle JSON into steer.gguf (no PyTorch).")
    parser.add_argument("bundle", type=Path, help="Path to studio_bundle_mect60k_x10.json")
    parser.add_argument("-o", "--out", type=Path, required=True, help="Output steer.gguf path")
    args = parser.parse_args()
    pack_steer_bundle(args.bundle, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
