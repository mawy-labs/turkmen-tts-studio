#!/usr/bin/env python3
"""Acoustic QA, no-pop-filter plosive detector, calibration drift check, and resident Turkmen ASR verifier."""

from __future__ import annotations

import json
import math
import os
import re
import socket
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np

ASR_SOCKET_DEFAULT = Path(os.environ.get("SES_ASR_SOCKET", str(Path.home() / ".cache" / "ses-agent" / "asr.sock")))
PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def read_wav_float32(path: Path) -> tuple[int, np.ndarray]:
    """Read 16-bit or 24-bit PCM mono WAV as float32 in [-1.0, 1.0]."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        # Sign-extend 24-bit little-endian to int32
        s = (b[:, 0].astype(np.int32)
             | (b[:, 1].astype(np.int32) << 8)
             | (b[:, 2].astype(np.int32) << 16))
        s = np.where(s & 0x800000, s - 0x1000000, s)
        data = s.astype(np.float32) / 8388608.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sw}")
    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)
    return sr, data


def write_wav_pcm24(path: Path, sr: int, samples: np.ndarray) -> None:
    """Write float32 [-1, 1] mono array as 24-bit signed little-endian PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0 - 1.0 / 8388608.0)
    ints = np.round(clipped * 8388608.0).astype(np.int32)
    b = np.empty((ints.size, 3), dtype=np.uint8)
    b[:, 0] = ints & 0xFF
    b[:, 1] = (ints >> 8) & 0xFF
    b[:, 2] = (ints >> 16) & 0xFF
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(3)
        wf.setframerate(sr)
        wf.writeframes(b.tobytes())


def db(val: float, floor: float = 1e-9) -> float:
    return 20.0 * math.log10(max(val, floor))


def detect_plosives(samples: np.ndarray, sr: int) -> list[dict[str, float]]:
    """Detect no-pop-filter plosive air blasts (strong 20-95 Hz burst vs 180-1200 Hz speech band)."""
    win = int(0.032 * sr)  # 32ms window (~1536 samples at 48k -> good 31Hz freq resolution)
    hop = int(0.010 * sr)  # 10ms hop
    if len(samples) < win:
        return []
    nfft = 1 << (win - 1).bit_length()
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    sub_mask = (freqs >= 20.0) & (freqs <= 95.0)
    mid_mask = (freqs >= 180.0) & (freqs <= 1200.0)
    hann = np.hanning(win).astype(np.float32)

    pop_frames: list[tuple[float, float, float]] = []
    for start in range(0, len(samples) - win, hop):
        seg = samples[start : start + win] * hann
        spec = np.abs(np.fft.rfft(seg, n=nfft))
        sub_rms = float(np.sqrt(np.mean(spec[sub_mask] ** 2))) / (win * 0.5)
        mid_rms = float(np.sqrt(np.mean(spec[mid_mask] ** 2))) / (win * 0.5)
        sub_db = db(sub_rms)
        mid_db = db(mid_rms)
        ratio_db = sub_db - mid_db
        # Real plosive air blast hits hard below 95Hz while exceeding mid vocal band
        if sub_db > -25.0 and ratio_db > 3.5:
            pop_frames.append((start / sr, sub_db, ratio_db))

    # Merge adjacent pop frames within 150ms into discrete pop events
    events: list[dict[str, float]] = []
    for t, sdb, rdb in pop_frames:
        if events and (t - events[-1]["end_s"]) <= 0.15:
            events[-1]["end_s"] = round(t + 0.032, 2)
            events[-1]["max_sub_db"] = round(max(events[-1]["max_sub_db"], sdb), 1)
            events[-1]["max_ratio_db"] = round(max(events[-1]["max_ratio_db"], rdb), 1)
        else:
            events.append({
                "time_s": round(t, 2),
                "end_s": round(t + 0.032, 2),
                "max_sub_db": round(sdb, 1),
                "max_ratio_db": round(rdb, 1),
            })
    return events


def analyze_acoustics(wav_path: Path, expected_text: str = "") -> dict[str, Any]:
    """Run full acoustic QA on a recorded 48k WAV."""
    sr, x = read_wav_float32(wav_path)
    total_s = len(x) / sr
    if len(x) == 0:
        return {"ok": False, "status": "fail", "warnings": ["Empty recording"], "duration_s": 0.0}

    # Remove DC offset
    x = x - float(np.mean(x))

    peak = float(np.max(np.abs(x)))
    peak_db = round(db(peak), 1)
    clipped_samples = int(np.sum(np.abs(x) >= 0.995))

    # 20ms frame RMS profile
    hop = int(0.02 * sr)
    nframes = max(1, len(x) // hop)
    frames = x[: nframes * hop].reshape(nframes, hop)
    frm_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    frm_db = np.array([db(float(v)) for v in frm_rms])

    # Noise floor from quietest 15% of frames
    q_count = max(1, int(nframes * 0.15))
    noise_floor_db = round(float(np.median(np.sort(frm_db)[:q_count])), 1)

    # Active speech frames: above max(noise_floor + 12 dB, -42 dB)
    thresh_db = max(noise_floor_db + 12.0, -42.0)
    active = np.where(frm_db > thresh_db)[0]
    if len(active) > 0:
        speech_start_s = round(float(active[0]) * 0.02, 2)
        speech_end_s = round(float(active[-1] + 1) * 0.02, 2)
        speech_s = round(max(0.0, speech_end_s - speech_start_s), 2)
        speech_rms_db = round(float(np.mean(frm_db[active])), 1)
    else:
        speech_start_s = 0.0
        speech_end_s = 0.0
        speech_s = 0.0
        speech_rms_db = -90.0

    snr_db = round(speech_rms_db - noise_floor_db, 1)

    # Spectral tilt (low 100-500 Hz vs high 1500-6000 Hz) for calibration consistency
    if len(active) >= 5:
        speech_seg = x[int(speech_start_s * sr) : int(speech_end_s * sr)]
        nfft = min(65536, 1 << (len(speech_seg) - 1).bit_length())
        spec = np.abs(np.fft.rfft(speech_seg[:nfft]))
        freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
        low_e = float(np.sqrt(np.mean(spec[(freqs >= 100) & (freqs <= 500)] ** 2)))
        hi_e = float(np.sqrt(np.mean(spec[(freqs >= 1500) & (freqs <= 6000)] ** 2)))
        spectral_tilt_db = round(db(low_e) - db(hi_e), 1)
    else:
        spectral_tilt_db = 0.0

    plosives = detect_plosives(x, sr)

    # Leading/trailing cut check (if speech starts within 40ms of clip start/end, user pressed Space too late/early)
    start_clipped = len(active) > 0 and speech_start_s < 0.04
    end_clipped = len(active) > 0 and (total_s - speech_end_s) < 0.04

    warnings: list[str] = []
    errors: list[str] = []

    if clipped_samples > 3 or peak_db > -0.8:
        errors.append(f"Clipping ({peak_db} dB) — Scarlett gain-y biraz peselt.")
    elif peak_db < -24.0:
        warnings.append(f"Ses biraz pes ({peak_db} dB) — mikrofona ýakynlaş ýa-da gain galdyr.")

    if speech_s < 0.9:
        errors.append(f"Gaty gysga ({speech_s}s) — hiç ses ýazylmadyk ýaly.")
    elif speech_s > 15.0:
        warnings.append(f"Uzyn klip ({speech_s}s) — Piper/Matcha üçin 14s-den gysga has gowy.")

    if noise_floor_db > -40.0:
        warnings.append(f"Otag sesi ýokary ({noise_floor_db} dB) — wentilýator/daşky sesi barla.")
    if snr_db < 20.0 and speech_s >= 0.9:
        warnings.append(f"SNR pes ({snr_db} dB).")

    if start_clipped:
        warnings.append("Başy kesilen bolup biler — Space basanyňdan 0.2s garaşyp başla.")
    if end_clipped:
        warnings.append("Soňy kesilen bolup biler — sözlem gutaranda 0.2s garaşyp sakla.")

    if plosives:
        times = ", ".join(f"{e['time_s']}s" for e in plosives[:3])
        warnings.append(f"Plosive (p/b urgy) tapyldy ({times}) — mikrofony 30-45° gyra öwür.")

    if expected_text and speech_s >= 0.9:
        cps = len(expected_text) / speech_s
        if cps > 26.0:
            warnings.append(f"Gaty çalt ýa-da söz galdyrylan bolup biler ({cps:.1f} harp/s).")
        elif cps < 5.0:
            warnings.append(f"Gaty haýal ({cps:.1f} harp/s).")

    status = "fail" if errors else ("warn" if warnings else "pass")
    return {
        "ok": status != "fail",
        "status": status,
        "sample_rate": sr,
        "duration_s": round(total_s, 2),
        "speech_s": speech_s,
        "speech_start_s": speech_start_s,
        "speech_end_s": speech_end_s,
        "peak_db": peak_db,
        "speech_rms_db": speech_rms_db,
        "noise_floor_db": noise_floor_db,
        "snr_db": snr_db,
        "spectral_tilt_db": spectral_tilt_db,
        "clipped_samples": clipped_samples,
        "plosives": plosives,
        "errors": errors,
        "warnings": warnings,
    }


def _norm_tk(s: str) -> str:
    s = PUNCT_RE.sub(" ", (s or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def _levenshtein(a: list[str] | str, b: list[str] | str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def verify_with_asr(wav_path: Path, expected_text: str, timeout: float = 15.0) -> dict[str, Any]:
    """Run resident Turkmen CUDA ASR worker on the recorded WAV and compute CER/WER."""
    sock_path = Path(os.getenv("SES_ASR_SOCKET", str(ASR_SOCKET_DEFAULT)))
    if not sock_path.exists():
        return {"available": False, "reason": "ASR socket not running"}

    with tempfile.TemporaryDirectory(prefix="tts_qa_asr_") as td:
        wav16 = Path(td) / "clip16k.wav"
        proc = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(wav_path),
                "-af", "highpass=f=85:poles=2",
                "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                str(wav16),
            ],
            capture_output=True,
            timeout=15.0,
        )
        if proc.returncode != 0 or not wav16.is_file():
            return {"available": False, "reason": "ffmpeg 16k conversion failed"}

        try:
            with socket.socket(socket.AF_UNIX) as conn:
                conn.settimeout(timeout)
                conn.connect(str(sock_path))
                req = {"action": "transcribe", "path": str(wav16), "language": "tk"}
                conn.sendall(json.dumps(req).encode("utf-8") + b"\n")
                with conn.makefile("rb") as stream:
                    line = stream.readline(65537)
        except OSError as exc:
            return {"available": False, "reason": f"ASR socket error: {exc}"}

    if not line:
        return {"available": False, "reason": "Empty ASR response"}
    row = json.loads(line)
    if not row.get("ok"):
        return {"available": False, "reason": str(row.get("error", "unknown"))}

    hyp = (row.get("text") or "").strip()
    ref_n = _norm_tk(expected_text)
    hyp_n = _norm_tk(hyp)
    cer = _levenshtein(ref_n, hyp_n) / max(1, len(ref_n))
    ref_w = ref_n.split()
    hyp_w = hyp_n.split()
    wer = _levenshtein(ref_w, hyp_w) / max(1, len(ref_w))
    match_pct = round(max(0.0, (1.0 - cer) * 100.0), 1)
    return {
        "available": True,
        "transcript": hyp,
        "cer": round(cer, 3),
        "wer": round(wer, 3),
        "match_pct": match_pct,
        "inference_ms": row.get("inference_ms"),
        "ok": cer <= 0.18,
    }


def compare_calibration(current: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """Compare today's calibration reading against Day 1 baseline."""
    rms_diff = round(current.get("speech_rms_db", 0.0) - baseline.get("speech_rms_db", 0.0), 1)
    tilt_diff = round(current.get("spectral_tilt_db", 0.0) - baseline.get("spectral_tilt_db", 0.0), 1)
    floor_diff = round(current.get("noise_floor_db", 0.0) - baseline.get("noise_floor_db", 0.0), 1)
    notes = []
    if abs(rms_diff) > 3.5:
        direction = "ýokary" if rms_diff > 0 else "pes"
        notes.append(f"Ses derejesi 1-nji günden {abs(rms_diff)} dB {direction} — Scarlett gain-y deňle.")
    if abs(tilt_diff) > 4.0:
        notes.append(f"Mikrofon aralygy/burçy üýtgän ýaly (spektr tapawudy {tilt_diff:+.1f} dB).")
    if floor_diff > 6.0:
        notes.append(f"Otag sesi 1-nji günden {floor_diff:+.1f} dB ýokary.")
    return {
        "matched": len(notes) == 0,
        "rms_diff_db": rms_diff,
        "tilt_diff_db": tilt_diff,
        "floor_diff_db": floor_diff,
        "notes": notes,
    }
