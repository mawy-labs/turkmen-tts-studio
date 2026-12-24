#!/usr/bin/env python3
"""Export recorded 48kHz 24-bit studio takes into ready-to-train Piper (VITS), Matcha-TTS, and 24k datasets.

Audio processing chain (studio-clean, zero robotic artifacts):
  1. Remove DC offset & apply phase-clean 85 Hz 2nd-order high-pass filter
     (removes sub-bass rumble & subtle no-pop-filter air thumps without thinning vocal warmth).
  2. Uniform energy-based silence trim with exact 100 ms leading + 150 ms trailing padding
     (critical for clean VITS / Matcha duration alignment).
  3. Gentle loudness normalization to -18 LUFS (TP -1.5 dB) — NO noise gate, NO heavy compression.
  4. Resample to 22,050 Hz 16-bit PCM mono (Piper / Matcha) and 24,000 Hz 16-bit PCM mono (universal).
  5. Stratified train/val split across all 5 styles so every emotion is validated cleanly.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

import audio_qa
from piper_phonemizer_tk import text_to_ipa

ROOT = Path(__file__).resolve().parent
TAKES_FILE = ROOT / "recordings" / "takes.jsonl"
EXPORTS_DIR = ROOT / "exports"

TARGET_LUFS = -18.0
TRUE_PEAK_DB = -1.5
TRUE_PEAK_LIN = 10.0 ** (TRUE_PEAK_DB / 20.0)  # ~0.8414
_LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.S)

STYLE_TO_ID = {
    "warm": 0,
    "cheerful": 1,
    "empathetic": 2,
    "serious": 3,
    "surprised": 4,
}


def trim_with_padding(sr: int, x: np.ndarray, lead_ms: int = 100, trail_ms: int = 150) -> np.ndarray:
    """Trim outer silence uniformly using a speech-relative threshold and keep exact padding."""
    x = x - float(np.mean(x))
    hop = int(0.01 * sr)  # 10ms
    nframes = max(1, len(x) // hop)
    frames = x[: nframes * hop].reshape(nframes, hop)
    frm_db = np.array([audio_qa.db(float(np.sqrt(np.mean(f ** 2)))) for f in frames])
    sorted_db = np.sort(frm_db)
    q_low = max(1, int(nframes * 0.15))
    floor_db = float(np.median(sorted_db[:q_low]))

    # Estimate active speech RMS so quiet takes don't lose soft edge fricatives (θ/s/ʃ/h/f)
    speech_frames = frm_db[frm_db > floor_db + 12.0]
    if len(speech_frames) >= 5:
        speech_rms_db = float(np.median(speech_frames))
    else:
        q_hi = max(1, int(nframes * 0.20))
        speech_rms_db = float(np.median(sorted_db[-q_hi:]))

    thresh = max(floor_db + 10.0, speech_rms_db - 22.0)
    thresh = min(thresh, speech_rms_db - 12.0)
    thresh = max(thresh, floor_db + 8.0)

    active = np.where(frm_db > thresh)[0]
    if len(active) == 0:
        return x

    lead = int(sr * lead_ms / 1000)
    trail = int(sr * trail_ms / 1000)
    start = max(0, int(active[0] * hop) - lead)
    end = min(len(x), int((active[-1] + 1) * hop) + trail)
    seg = x[start:end].copy()

    # Smooth 8ms edge fade so zero clicks occur at clip boundaries
    fade = min(int(0.008 * sr), len(seg) // 4)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        seg[:fade] *= ramp
        seg[-fade:] *= ramp[::-1]

    # If the raw recording didn't have enough natural silence at the edges, pad gently with zeros
    need_lead = max(0, lead - (int(active[0] * hop) - start))
    need_trail = max(0, trail - (end - int((active[-1] + 1) * hop)))
    if need_lead > 0 or need_trail > 0:
        seg = np.concatenate([
            np.zeros(need_lead, dtype=np.float32),
            seg,
            np.zeros(need_trail, dtype=np.float32),
        ])
    return seg


def _measure_lufs_tp(wav_path: Path) -> tuple[float | None, float | None]:
    """Pass-1 EBU R128 measurement via ffmpeg loudnorm (no audio modification)."""
    proc = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "info",
            "-i", str(wav_path),
            "-af", f"loudnorm=I={TARGET_LUFS}:TP={TRUE_PEAK_DB}:LRA=11:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    m = _LOUDNORM_JSON_RE.search(proc.stderr or "")
    if not m:
        return None, None
    stats = json.loads(m.group(0))
    try:
        in_i = float(stats.get("input_i", "-inf"))
        in_tp = float(stats.get("input_tp", "-inf"))
    except (TypeError, ValueError):
        return None, None
    if not math.isfinite(in_i) or not math.isfinite(in_tp):
        return None, None
    return in_i, in_tp


def _active_rms_db(sr: int, x: np.ndarray) -> float:
    """Fallback active-speech RMS estimate if a clip is too short for R128 gating."""
    hop = int(0.01 * sr)
    nframes = max(1, len(x) // hop)
    frames = x[: nframes * hop].reshape(nframes, hop)
    frm_db = np.array([audio_qa.db(float(np.sqrt(np.mean(f ** 2)))) for f in frames])
    sorted_db = np.sort(frm_db)
    floor_db = float(np.median(sorted_db[: max(1, int(nframes * 0.15))]))
    speech = frm_db[frm_db > floor_db + 12.0]
    if len(speech) >= 3:
        return float(np.median(speech))
    return float(np.median(sorted_db[-max(1, int(nframes * 0.25)) :]))


def master_and_resample(src_48k: Path, dst_22k: Path, dst_24k: Path) -> float:
    """Clean studio master from 48k 24-bit -> 22.05k 16-bit & 24k 16-bit WAVs. Returns final duration (s).

    Uses 85 Hz HPF -> speech-relative silence trim -> 2-pass pure linear gain to -18 LUFS
    (with a transparent -1.5 dB lookahead limiter only when a transient peak exceeds ceiling)
    so short clips never get dynamic loudnorm pumping.
    """
    with tempfile.TemporaryDirectory(prefix="tts_exp_") as td:
        tmp_hp = Path(td) / "hp_48k.wav"
        tmp_trim = Path(td) / "trimmed_48k.wav"

        # 1. Remove sub-bass rumble / plosive air before measuring silence floor and loudness
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(src_48k),
                "-af", "highpass=f=85:poles=2",
                "-ac", "1", "-c:a", "pcm_s24le",
                str(tmp_hp),
            ],
            check=True,
            timeout=30,
        )

        # 2. Speech-relative trim with consistent 100ms lead / 150ms trail padding
        sr, x = audio_qa.read_wav_float32(tmp_hp)
        trimmed = trim_with_padding(sr, x, lead_ms=100, trail_ms=150)
        audio_qa.write_wav_pcm24(tmp_trim, sr, trimmed)

        # 3. Pass-1 EBU R128 loudness measurement -> pure linear gain (zero dynamic pumping)
        in_i, in_tp = _measure_lufs_tp(tmp_trim)
        if in_i is None or in_tp is None:
            in_i = _active_rms_db(sr, trimmed)
            in_tp = audio_qa.db(float(np.max(np.abs(trimmed)))) if len(trimmed) else -96.0
        gain_db = max(-24.0, min(30.0, TARGET_LUFS - in_i))

        af_parts = [f"volume={gain_db:.3f}dB"]
        if in_tp + gain_db > TRUE_PEAK_DB:
            af_parts.append(f"alimiter=limit={TRUE_PEAK_LIN:.4f}:attack=5:release=50:level=disabled")
        af = ",".join(af_parts)

        # 4. Render 22.05k and 24k 16-bit PCM mono
        for out_path, target_sr in ((dst_22k, 22050), (dst_24k, 24000)):
            out_path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(tmp_trim),
                    "-af", af,
                    "-ac", "1", "-ar", str(target_sr), "-c:a", "pcm_s16le",
                    str(out_path),
                ],
                check=True,
                timeout=30,
            )

    sr22, y22 = audio_qa.read_wav_float32(dst_22k)
    return round(len(y22) / sr22, 3)


def export_all(val_ratio: float = 0.05, include_warnings: bool = True, max_cer: float = 0.25) -> dict:
    if not TAKES_FILE.is_file():
        print("No takes recorded yet in recordings/takes.jsonl.")
        return {"exported": 0}

    takes: list[dict] = []
    for line in TAKES_FILE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("id") == "cal_0001":
            continue
        qa = rec.get("qa", {})
        if not qa.get("ok", True):
            continue
        if not include_warnings and qa.get("status") != "pass":
            continue
        asr = rec.get("asr") or {}
        if asr.get("available") and float(asr.get("cer", 0.0)) > max_cer:
            continue
        wav_path = ROOT / rec["wav_48k"]
        if wav_path.is_file():
            takes.append(rec)

    if not takes:
        print("0 eligible takes to export.")
        return {"exported": 0}

    piper_dir = EXPORTS_DIR / "piper_22k"
    matcha_dir = EXPORTS_DIR / "matcha_22k"
    univ_dir = EXPORTS_DIR / "universal_24k"
    for d in (piper_dir / "wavs", matcha_dir / "wavs", univ_dir / "wavs"):
        d.mkdir(parents=True, exist_ok=True)

    rows = []
    total_sec = 0.0
    for rec in sorted(takes, key=lambda r: r["id"]):
        utt_id = rec["id"]
        style = rec.get("style", "warm")
        style_id = STYLE_TO_ID.get(style, 0)
        text = rec["text"].strip()
        ipa = text_to_ipa(text)
        src = ROOT / rec["wav_48k"]

        w22_piper = piper_dir / "wavs" / f"{utt_id}.wav"
        w24 = univ_dir / "wavs" / f"{utt_id}.wav"
        dur_s = master_and_resample(src, w22_piper, w24)
        # Hardlink/copy 22k WAV into matcha_dir/wavs so both folders are self-contained without doubling disk usage
        w22_matcha = matcha_dir / "wavs" / f"{utt_id}.wav"
        if w22_matcha.exists():
            w22_matcha.unlink()
        try:
            w22_matcha.hardlink_to(w22_piper)
        except OSError:
            w22_matcha.write_bytes(w22_piper.read_bytes())

        total_sec += dur_s
        rows.append({
            "id": utt_id,
            "style": style,
            "style_id": style_id,
            "text": text,
            "ipa": ipa,
            "duration_s": dur_s,
            "wav_22k": f"wavs/{utt_id}.wav",
            "wav_24k": f"wavs/{utt_id}.wav",
        })

    # Stratified train/val split across styles
    rng = random.Random(42)
    by_style: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_style[r["style"]].append(r)

    train_rows, val_rows = [], []
    for st, items in sorted(by_style.items()):
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio))) if len(items) >= 10 else 0
        val_rows.extend(items[:n_val])
        train_rows.extend(items[n_val:])

    # 1. Piper multi-style metadata (wav_id|style_name|text) + IPA version + single-style
    with (piper_dir / "metadata.csv").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(f"{r['id']}|{r['style']}|{r['text']}\n")
    with (piper_dir / "metadata_ipa.csv").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(f"{r['id']}|{r['style']}|{r['ipa']}\n")
    with (piper_dir / "metadata_single.csv").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(f"{r['id']}|{r['text']}\n")
    (piper_dir / "styles.json").write_text(json.dumps(STYLE_TO_ID, indent=2) + "\n", encoding="utf-8")

    # 2. Matcha-TTS filelists (wavs/id.wav|style_id|text and IPA version)
    for fname, subset in (("train.txt", train_rows), ("val.txt", val_rows)):
        with (matcha_dir / fname).open("w", encoding="utf-8") as f:
            for r in subset:
                f.write(f"{r['wav_22k']}|{r['style_id']}|{r['text']}\n")
        with (matcha_dir / fname.replace(".txt", "_ipa.txt")).open("w", encoding="utf-8") as f:
            for r in subset:
                f.write(f"{r['wav_22k']}|{r['style_id']}|{r['ipa']}\n")
    (matcha_dir / "styles.json").write_text(json.dumps(STYLE_TO_ID, indent=2) + "\n", encoding="utf-8")

    # 3. Universal 24k JSONL
    with (univ_dir / "metadata.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "exported": len(rows),
        "train": len(train_rows),
        "val": len(val_rows),
        "total_duration_s": round(total_sec, 1),
        "total_duration_min": round(total_sec / 60.0, 2),
        "by_style": {k: len(v) for k, v in sorted(by_style.items())},
        "outputs": {
            "piper": str(piper_dir),
            "matcha": str(matcha_dir),
            "universal_24k": str(univ_dir),
        },
    }
    (EXPORTS_DIR / "export_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--strict", action="store_true", help="Exclude clips with acoustic warnings")
    ap.add_argument("--max-cer", type=float, default=0.25)
    args = ap.parse_args()
    export_all(val_ratio=args.val_ratio, include_warnings=not args.strict, max_cer=args.max_cer)
