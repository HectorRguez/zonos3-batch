#!/usr/bin/env python3
"""Render 720x110 captioned waveform MP4 cards and `showcase/` assets for HectorRguez/ZONOS3-Mini-Batch-GGUF.

Reads `samples/manifest.json` and synthesized `<wav-dir>/<id>.wav` files, then produces a single upload-ready
`<out-dir>/showcase/` directory:
  - `<out-dir>/showcase/cards/<id>.mp4`   720x110 H.264/AAC captioned waveform cards
  - `<out-dir>/showcase/audio/<id>.wav`   lossless 44.1 kHz mono PCM16 WAVs (loudness-matched by default)
  - `<out-dir>/showcase/mp3/<id>.mp3`     192 kbps MP3 previews (for HF Model Card inline `<audio>`)
  - `<out-dir>/showcase/metadata.jsonl`   measured durations & per-clip metadata
  - `<out-dir>/showcase/manifest.json`    verbatim showcase manifest
  - `<out-dir>/showcase/requests.jsonl`   verbatim JSONL requests (if present next to manifest.json)
  - `<out-dir>/showcase/metrics.json`     L4 synthesis run stats (if present in `<wav-dir>/metrics.json`)

Requires only Python 3.10+ stdlib and `ffmpeg` / `ffprobe`. Uses ffmpeg's `drawtext` filter when
available (standard on Linux/Ubuntu), with a built-in pure-Python PNG bitmap-font fallback so the
script also works cleanly on minimal ffmpeg builds without libfreetype (e.g. Homebrew macOS).
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

CARD_W = 720
CARD_H = 110
WAVE_X = 16
WAVE_Y = 54
WAVE_W = 688
WAVE_H = 46
FPS = 30

BG_HEX = "0x0f172a"
BG_RGB = (15, 23, 42)
BORDER_RGB = (30, 41, 59)
UNPLAYED_WAVE_HEX = "0x334155"
FULL_ACCENT_HEX = "0x38bdf8"
FULL_ACCENT_RGB = (56, 189, 248)
KEEP2_ACCENT_HEX = "0x34d399"
KEEP2_ACCENT_RGB = (52, 211, 153)
TEXT_MAIN_RGB = (248, 250, 252)
TEXT_MUTED_RGB = (148, 163, 184)
TEXT_DIM_RGB = (100, 116, 139)

# Compact 5x7 ASCII bitmap font used only when ffmpeg lacks `drawtext` (e.g. Homebrew macOS).
FONT_5X7: dict[str, tuple[int, ...]] = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "!": (4, 4, 4, 4, 4, 0, 4),
    "\"": (10, 10, 0, 0, 0, 0, 0),
    "#": (10, 31, 10, 10, 31, 10, 0),
    "%": (25, 26, 4, 4, 11, 19, 0),
    "&": (12, 18, 20, 8, 21, 18, 13),
    "'": (4, 4, 0, 0, 0, 0, 0),
    "(": (2, 4, 8, 8, 8, 4, 2),
    ")": (8, 4, 2, 2, 2, 4, 8),
    "*": (0, 4, 21, 14, 21, 4, 0),
    "+": (0, 4, 4, 31, 4, 4, 0),
    ",": (0, 0, 0, 0, 4, 4, 8),
    "-": (0, 0, 0, 31, 0, 0, 0),
    ".": (0, 0, 0, 0, 0, 4, 0),
    "/": (1, 2, 2, 4, 8, 8, 16),
    "0": (14, 17, 19, 21, 25, 17, 14),
    "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 6, 8, 16, 31),
    "3": (30, 1, 1, 14, 1, 1, 30),
    "4": (2, 6, 10, 18, 31, 2, 2),
    "5": (31, 16, 30, 1, 1, 17, 14),
    "6": (6, 8, 16, 30, 17, 17, 14),
    "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14),
    "9": (14, 17, 17, 15, 1, 2, 12),
    ":": (0, 0, 4, 0, 0, 4, 0),
    ";": (0, 0, 4, 0, 4, 4, 8),
    "=": (0, 0, 31, 0, 31, 0, 0),
    "?": (14, 17, 1, 6, 4, 0, 4),
    "_": (0, 0, 0, 0, 0, 0, 31),
    "|": (4, 4, 4, 4, 4, 4, 4),
    "A": (14, 17, 17, 31, 17, 17, 17),
    "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (14, 17, 16, 16, 16, 17, 14),
    "D": (28, 18, 17, 17, 17, 18, 28),
    "E": (31, 16, 16, 30, 16, 16, 31),
    "F": (31, 16, 16, 30, 16, 16, 16),
    "G": (14, 17, 16, 23, 17, 17, 14),
    "H": (17, 17, 17, 31, 17, 17, 17),
    "I": (14, 4, 4, 4, 4, 4, 14),
    "J": (7, 2, 2, 2, 18, 18, 12),
    "K": (17, 18, 20, 24, 20, 18, 17),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17),
    "N": (17, 25, 21, 19, 17, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14),
    "P": (30, 17, 17, 30, 16, 16, 16),
    "Q": (14, 17, 17, 17, 21, 18, 13),
    "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (14, 17, 16, 14, 1, 17, 14),
    "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14),
    "V": (17, 17, 17, 17, 17, 10, 4),
    "W": (17, 17, 17, 21, 21, 27, 17),
    "X": (17, 17, 10, 4, 10, 17, 17),
    "Y": (17, 17, 10, 4, 4, 4, 4),
    "Z": (31, 1, 2, 4, 8, 16, 31),
    "a": (0, 0, 14, 1, 15, 17, 15),
    "b": (16, 16, 30, 17, 17, 17, 30),
    "c": (0, 0, 14, 16, 16, 17, 14),
    "d": (1, 1, 15, 17, 17, 17, 15),
    "e": (0, 0, 14, 17, 31, 16, 14),
    "f": (6, 8, 28, 8, 8, 8, 8),
    "g": (0, 0, 15, 17, 15, 1, 14),
    "h": (16, 16, 30, 17, 17, 17, 17),
    "i": (4, 0, 12, 4, 4, 4, 14),
    "j": (2, 0, 6, 2, 2, 18, 12),
    "k": (16, 16, 18, 20, 24, 20, 18),
    "l": (12, 4, 4, 4, 4, 4, 14),
    "m": (0, 0, 26, 21, 21, 21, 17),
    "n": (0, 0, 30, 17, 17, 17, 17),
    "o": (0, 0, 14, 17, 17, 17, 14),
    "p": (0, 0, 30, 17, 30, 16, 16),
    "q": (0, 0, 15, 17, 15, 1, 1),
    "r": (0, 0, 22, 24, 16, 16, 16),
    "s": (0, 0, 15, 16, 14, 1, 30),
    "t": (8, 8, 28, 8, 8, 9, 6),
    "u": (0, 0, 17, 17, 17, 17, 15),
    "v": (0, 0, 17, 17, 17, 10, 4),
    "w": (0, 0, 17, 17, 21, 21, 10),
    "x": (0, 0, 17, 10, 4, 10, 17),
    "y": (0, 0, 17, 17, 15, 1, 14),
    "z": (0, 0, 31, 2, 4, 8, 31),
}


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}")
    return proc


@functools.lru_cache(maxsize=1)
def has_drawtext() -> bool:
    out = run(["ffmpeg", "-hide_banner", "-filters"]).stdout
    return any(" drawtext " in line for line in out.splitlines())


@functools.lru_cache(maxsize=1)
def find_system_fonts() -> tuple[str | None, str | None]:
    bold_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ]
    reg_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    bold = next((p for p in bold_candidates if Path(p).is_file()), None)
    reg = next((p for p in reg_candidates if Path(p).is_file()), None)
    return bold, reg


def probe_duration(path: Path) -> float:
    out = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    ).stdout.strip()
    return float(out)


def clean_ascii_caption(text: str) -> str:
    return (
        text.replace("—", "-")
        .replace("–", "-")
        .replace("·", "|")
        .replace("×", "x")
        .replace("…", "...")
    )


def escape_drawtext(text: str) -> str:
    return (
        text.replace("\\", r"\\")
        .replace(":", r"\:")
        .replace("'", r"\'")
        .replace("%", r"\%")
        .replace(",", r"\,")
    )


def format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    return f"{total // 60}:{total % 60:02d}"


def write_png_rgb(path: Path, width: int, height: int, pixels: bytearray) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)
        raw.extend(pixels[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def write_wipe_mask_png(path: Path) -> None:
    """1440x110 RGB wipe mask: left 720 cols white (played), right 720 cols black (unplayed)."""
    w, h = CARD_W * 2, CARD_H
    row = bytes([255, 255, 255] * CARD_W + [0, 0, 0] * CARD_W)
    pixels = bytearray(row * h)
    write_png_rgb(path, w, h, pixels)


def write_header_png_fallback(
    path: Path,
    title_line: str,
    controls_line: str,
    badge_line: str,
    dur_line: str,
    accent_rgb: tuple[int, int, int],
) -> None:
    """Pure-Python 720x110 dark card template with crisp 2x/1x bitmap captions (no libfreetype needed)."""
    buf = bytearray(CARD_W * CARD_H * 3)

    def fill_rect(x0: int, y0: int, w: int, h: int, rgb: tuple[int, int, int]) -> None:
        r, g, b = rgb
        for y in range(max(0, y0), min(CARD_H, y0 + h)):
            row_off = y * CARD_W * 3
            for x in range(max(0, x0), min(CARD_W, x0 + w)):
                idx = row_off + x * 3
                buf[idx] = r
                buf[idx + 1] = g
                buf[idx + 2] = b

    def draw_text(x: int, y: int, text: str, rgb: tuple[int, int, int], scale: int = 1) -> None:
        cx = x
        for ch in clean_ascii_caption(text):
            glyph = FONT_5X7.get(ch, FONT_5X7[" "])
            for gy, bits in enumerate(glyph):
                for gx in range(5):
                    if bits & (1 << (4 - gx)):
                        fill_rect(cx + gx * scale, y + gy * scale, scale, scale, rgb)
            cx += 6 * scale

    fill_rect(0, 0, CARD_W, CARD_H, BG_RGB)
    # Border & divider
    fill_rect(0, 0, CARD_W, 1, BORDER_RGB)
    fill_rect(0, CARD_H - 1, CARD_W, 1, BORDER_RGB)
    fill_rect(0, 0, 1, CARD_H, BORDER_RGB)
    fill_rect(CARD_W - 1, 0, 1, CARD_H, BORDER_RGB)
    fill_rect(WAVE_X, 46, WAVE_W, 1, BORDER_RGB)

    badge_clean = clean_ascii_caption(badge_line)
    badge_w = len(badge_clean) * 6
    badge_x = CARD_W - WAVE_X - badge_w
    # Draw subtle pill background behind decoder/speed badge
    fill_rect(badge_x - 6, 9, badge_w + 12, 15, BORDER_RGB)
    draw_text(badge_x, 13, badge_clean, accent_rgb, scale=1)

    title_clean = clean_ascii_caption(title_line)
    avail_w = badge_x - WAVE_X - 18
    scale = 2 if len(title_clean) * 12 <= avail_w else 1
    max_chars = max(12, avail_w // (6 * scale))
    if len(title_clean) > max_chars:
        title_clean = title_clean[: max_chars - 3].rstrip() + "..."
    title_y = 10 if scale == 2 else 13
    draw_text(WAVE_X, title_y, title_clean, TEXT_MAIN_RGB, scale=scale)

    dur_w = len(dur_line) * 6
    dur_x = CARD_W - WAVE_X - dur_w
    ctrl_clean = clean_ascii_caption(controls_line)
    max_ctrl = max(12, (dur_x - WAVE_X - 14) // 6)
    if len(ctrl_clean) > max_ctrl:
        ctrl_clean = ctrl_clean[: max_ctrl - 3].rstrip() + "..."
    draw_text(WAVE_X, 32, ctrl_clean, TEXT_MUTED_RGB, scale=1)
    draw_text(dur_x, 32, dur_line, TEXT_DIM_RGB, scale=1)
    write_png_rgb(path, CARD_W, CARD_H, buf)


def render_header_png_drawtext(
    path: Path,
    title_line: str,
    controls_line: str,
    badge_line: str,
    dur_line: str,
    accent_hex: str,
) -> None:
    bold_font, reg_font = find_system_fonts()
    fb = f":fontfile='{bold_font}'" if bold_font else ""
    fr = f":fontfile='{reg_font}'" if reg_font else ""
    if len(title_line) > 56:
        title_line = title_line[:53].rstrip() + "..."
    if len(controls_line) > 84:
        controls_line = controls_line[:81].rstrip() + "..."
    t_esc = escape_drawtext(title_line)
    c_esc = escape_drawtext(controls_line)
    b_esc = escape_drawtext(badge_line)
    d_esc = escape_drawtext(dur_line)
    vf = (
        f"drawbox=x=0:y=0:w={CARD_W}:h={CARD_H}:color=0x1e293b:t=1,"
        f"drawbox=x={WAVE_X}:y=46:w={WAVE_W}:h=1:color=0x1e293b:t=fill,"
        f"drawtext=text='{t_esc}'{fb}:fontsize=13:fontcolor=0xf8fafc:x={WAVE_X}:y=11,"
        f"drawtext=text='{b_esc}'{fb}:fontsize=11:fontcolor={accent_hex}:box=1:boxcolor=0x1e293b:boxborderw=4:x=w-{WAVE_X}-text_w-4:y=11,"
        f"drawtext=text='{c_esc}'{fr}:fontsize=11:fontcolor=0x94a3b8:x={WAVE_X}:y=29,"
        f"drawtext=text='{d_esc}'{fr}:fontsize=11:fontcolor=0x64748b:x=w-{WAVE_X}-text_w:y=29"
    )
    run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={BG_HEX}:s={CARD_W}x{CARD_H}:d=1",
            "-vf",
            vf,
            "-frames:v",
            "1",
            str(path),
        ]
    )


def normalize_audio(src_wav: Path, dst_wav: Path, dst_mp3: Path, *, normalize: bool) -> float:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    dst_mp3.parent.mkdir(parents=True, exist_ok=True)
    if normalize:
        af = "highpass=f=60,loudnorm=I=-16:TP=-1.5:LRA=11"
        run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src_wav),
                "-af",
                af,
                "-ar",
                "44100",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(dst_wav),
            ]
        )
    else:
        shutil.copy2(src_wav, dst_wav)

    run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(dst_wav),
            "-ar",
            "44100",
            "-ac",
            "1",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(dst_mp3),
        ]
    )
    return probe_duration(dst_wav)


def render_card_mp4(clip: dict, wav_path: Path, out_mp4: Path, duration_s: float) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    is_keep2 = clip.get("decoder") == "keep2"
    accent_hex = KEEP2_ACCENT_HEX if is_keep2 else FULL_ACCENT_HEX
    accent_rgb = KEEP2_ACCENT_RGB if is_keep2 else FULL_ACCENT_RGB

    voice_label = clip.get("voice_label") or clip["voice"]
    title = clip.get("title") or clip["id"]
    title_line = f"{voice_label}  |  {title}"
    controls_line = f"Controls: {clip.get('controls_label', 'unsteered')}"
    badge_line = f"{clip.get('decoder_label', clip.get('decoder', 'full'))}  |  {clip.get('speed_label', '')}".strip(" |")
    dur_line = format_mmss(duration_s)

    with tempfile.TemporaryDirectory(prefix="zonos3-card-") as tmp_s:
        tmp = Path(tmp_s)
        header_png = tmp / "header.png"
        wave_dim_png = tmp / "wave_dim.png"
        wave_lit_png = tmp / "wave_lit.png"
        card_dim_png = tmp / "card_dim.png"
        card_lit_png = tmp / "card_lit.png"
        wipe_png = tmp / "wipe.png"

        if has_drawtext():
            render_header_png_drawtext(header_png, title_line, controls_line, badge_line, dur_line, accent_hex)
        else:
            write_header_png_fallback(header_png, title_line, controls_line, badge_line, dur_line, accent_rgb)
        write_wipe_mask_png(wipe_png)

        # Render full-clip waveforms (unplayed slate + played accent) with transparent backgrounds
        for dst, color in ((wave_dim_png, UNPLAYED_WAVE_HEX), (wave_lit_png, accent_hex)):
            run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(wav_path),
                    "-filter_complex",
                    f"[0:a]aformat=channel_layouts=mono,showwavespic=s={WAVE_W}x{WAVE_H}:colors={color}:scale=sqrt[w]",
                    "-map",
                    "[w]",
                    "-frames:v",
                    "1",
                    str(dst),
                ]
            )

        # Composite unplayed and played static card frames once
        for wave_png, card_png in ((wave_dim_png, card_dim_png), (wave_lit_png, card_lit_png)):
            run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(header_png),
                    "-i",
                    str(wave_png),
                    "-filter_complex",
                    f"[0:v][1:v]overlay={WAVE_X}:{WAVE_Y}:format=auto",
                    "-frames:v",
                    "1",
                    str(card_png),
                ]
            )

        dur_expr = f"{max(duration_s, 0.1):.6f}"
        # Stationary left-to-right progress reveal in planar RGB (full 0..255 mask on all channels)
        fc = (
            f"[0:v]format=gbrp[dim];"
            f"[1:v]format=gbrp[lit];"
            f"[2:v]crop={CARD_W}:{CARD_H}:'max(16,min(704,704-floor({WAVE_W}*t/{dur_expr})))':0,format=gbrp[mask];"
            f"[dim][lit][mask]maskedmerge[revealed];"
            f"color=c=0xf8fafc:s=2x{WAVE_H}:r={FPS}:d={dur_expr},format=gbrp[bar];"
            f"[revealed][bar]overlay=x='min({WAVE_X + WAVE_W - 2},{WAVE_X}+floor({WAVE_W}*t/{dur_expr}))':y={WAVE_Y}:shortest=1,format=yuv420p[v]"
        )
        run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-loop",
                "1",
                "-r",
                str(FPS),
                "-t",
                dur_expr,
                "-i",
                str(card_dim_png),
                "-loop",
                "1",
                "-r",
                str(FPS),
                "-t",
                dur_expr,
                "-i",
                str(card_lit_png),
                "-loop",
                "1",
                "-r",
                str(FPS),
                "-t",
                dur_expr,
                "-i",
                str(wipe_png),
                "-i",
                str(wav_path),
                "-filter_complex",
                fc,
                "-map",
                "[v]",
                "-map",
                "3:a",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "22",
                "-profile:v",
                "main",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "44100",
                "-movflags",
                "+faststart",
                "-shortest",
                str(out_mp4),
            ]
        )


def strip_pause_markers(text: str) -> str:
    return "".join(ch for ch in text if not (0xE000 <= ord(ch) <= 0xE00A))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render 720x110 showcase MP4 cards + HF WAV/MP3/metadata.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parent / "manifest.json",
        help="Path to showcase manifest.json",
    )
    parser.add_argument("--wav-dir", type=Path, required=True, help="Directory containing raw <id>.wav files")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for cards/ and hf/")
    parser.add_argument("--no-normalize", action="store_true", help="Keep raw WAV levels without -16 LUFS loudnorm")
    parser.add_argument("--ids", nargs="*", help="Optional subset of clip ids to render")
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    clips = manifest["clips"]
    if args.ids:
        wanted = set(args.ids)
        clips = [c for c in clips if c["id"] in wanted]
        if not clips:
            print(f"No clips matched --ids {args.ids}", file=sys.stderr)
            return 1

    showcase_dir = args.out_dir / "showcase"
    cards_dir = showcase_dir / "cards"
    audio_dir = showcase_dir / "audio"
    mp3_dir = showcase_dir / "mp3"
    showcase_dir.mkdir(parents=True, exist_ok=True)

    metadata_rows: list[dict] = []
    for clip in clips:
        cid = clip["id"]
        src_wav = args.wav_dir / f"{cid}.wav"
        if not src_wav.is_file():
            print(f"Missing raw WAV: {src_wav}", file=sys.stderr)
            return 1
        dst_wav = audio_dir / f"{cid}.wav"
        dst_mp3 = mp3_dir / f"{cid}.mp3"
        dst_mp4 = cards_dir / f"{cid}.mp4"
        duration_s = normalize_audio(src_wav, dst_wav, dst_mp3, normalize=not args.no_normalize)
        render_card_mp4(clip, dst_wav, dst_mp4, duration_s)
        metadata_rows.append(
            {
                "file_name": f"audio/{cid}.wav",
                "id": cid,
                "group": clip.get("group", ""),
                "ab_role": clip.get("ab_role", ""),
                "title": clip.get("title", cid),
                "voice": clip["voice"],
                "voice_label": clip.get("voice_label", clip["voice"]),
                "language": clip["language"],
                "decoder": clip["decoder"],
                "decoder_label": clip.get("decoder_label", clip["decoder"]),
                "speed_label": clip.get("speed_label", ""),
                "seed": clip["seed"],
                "controls": json.dumps(clip.get("controls", {}), sort_keys=True),
                "controls_label": clip.get("controls_label", "unsteered"),
                "duration_s": round(duration_s, 3),
                "text": strip_pause_markers(clip["input"]),
            }
        )
        print(f"Rendered {cid}: {duration_s:.2f}s -> {dst_mp4} (+ WAV/MP3)")

    meta_path = showcase_dir / "metadata.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for row in metadata_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    shutil.copy2(args.manifest, showcase_dir / "manifest.json")
    req_src = args.manifest.parent / "requests.jsonl"
    if req_src.is_file():
        shutil.copy2(req_src, showcase_dir / "requests.jsonl")
    metrics_src = args.wav_dir / "metrics.json"
    if metrics_src.is_file():
        shutil.copy2(metrics_src, showcase_dir / "metrics.json")
    print(f"Wrote {len(metadata_rows)} metadata rows and showcase bundle to {showcase_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
