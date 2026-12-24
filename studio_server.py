#!/usr/bin/env python3
"""Local FastAPI studio server for recording a lossless 48kHz multi-style Turkmen TTS dataset.

Captures raw float32le 48kHz mono directly from PipeWire (e.g. Focusrite Scarlett Solo)
via `parecord` — bypassing browser AGC/AEC/WebM compression — with live metering,
no-pop-filter plosive detection, and resident Turkmen CUDA ASR verification.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import audio_qa

ROOT = Path(__file__).resolve().parent
PROMPTS_FILE = ROOT / "prompts" / "master_prompts.jsonl"
RAW_DIR = ROOT / "recordings" / "raw_48k"
DRAFT_DIR = ROOT / "recordings" / "drafts"
CAL_DIR = ROOT / "recordings" / "calibration"
TAKES_FILE = ROOT / "recordings" / "takes.jsonl"
SKIPPED_FILE = ROOT / "recordings" / "skipped.json"
BASELINE_FILE = CAL_DIR / "baseline.json"

SAMPLE_RATE = 48000
BLOCK_SAMPLES = 2400  # 50 ms at 48 kHz -> 20 Hz meter updates

for d in (RAW_DIR, DRAFT_DIR, CAL_DIR):
    d.mkdir(parents=True, exist_ok=True)


def list_pipewire_sources() -> list[dict[str, Any]]:
    """Return available PipeWire input sources (excluding monitor sinks)."""
    default_src = ""
    try:
        info = subprocess.check_output(["pactl", "info"], text=True, timeout=3)
        for line in info.splitlines():
            if line.startswith("Default Source:"):
                default_src = line.split(":", 1)[1].strip()
    except Exception:
        pass

    sources: list[dict[str, Any]] = []
    try:
        out = subprocess.check_output(["pactl", "list", "short", "sources"], text=True, timeout=3)
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            name = parts[1].strip()
            if ".monitor" in name:
                continue
            label = name
            if "Scarlett_Solo" in name:
                ch = "Mic1 (XLR)" if "Mic1" in name else ("Mic2 (Inst)" if "Mic2" in name else "USB")
                label = f"Focusrite Scarlett Solo — {ch}"
            elif "pci-" in name:
                label = "Built-in Laptop Mic"
            sources.append({
                "name": name,
                "label": label,
                "spec": parts[3].strip(),
                "is_default": name == default_src,
            })
    except Exception:
        pass
    # Prefer Scarlett Mic1 first
    sources.sort(key=lambda s: (0 if "Scarlett" in s["name"] and "Mic1" in s["name"] else (1 if s["is_default"] else 2)))
    return sources


class AudioCaptureEngine:
    """Single-stream PipeWire 48kHz float32le reader for both live monitoring and lossless recording."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._recording = False
        self._device: str | None = None
        self._chunks: list[np.ndarray] = []
        self._rec_started_at = 0.0
        self._meter: dict[str, Any] = {
            "active": False,
            "recording": False,
            "rms_db": -90.0,
            "peak_db": -90.0,
            "clip": False,
            "plosive_now": False,
            "rec_elapsed_s": 0.0,
            "device": "",
            "error": None,
        }
        # Precompute 50ms FFT masks for live plosive indicator
        nfft = 4096
        freqs = np.fft.rfftfreq(nfft, d=1.0 / SAMPLE_RATE)
        self._nfft = nfft
        self._sub_mask = (freqs >= 20.0) & (freqs <= 95.0)
        self._mid_mask = (freqs >= 180.0) & (freqs <= 1200.0)
        self._hann = np.hanning(BLOCK_SAMPLES).astype(np.float32)

    def _start_stream_locked(self, device: str | None) -> None:
        if self._running and self._device == device and self._proc and self._proc.poll() is None:
            return
        self._stop_stream_locked()
        cmd = [
            "parecord",
            "--raw",
            "--format=float32le",
            f"--rate={SAMPLE_RATE}",
            "--channels=1",
            "--latency-msec=25",
        ]
        if device:
            cmd.append(f"--device={device}")
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._device = device
        self._running = True
        self._meter["active"] = True
        self._meter["device"] = device or "default"
        self._meter["error"] = None
        self._thread = threading.Thread(target=self._reader_loop, args=(self._proc,), daemon=True)
        self._thread.start()

    def _stop_stream_locked(self) -> None:
        self._running = False
        self._recording = False
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._meter.update({
            "active": False,
            "recording": False,
            "rms_db": -90.0,
            "peak_db": -90.0,
            "clip": False,
            "plosive_now": False,
            "rec_elapsed_s": 0.0,
        })

    def _reader_loop(self, proc: subprocess.Popen[bytes]) -> None:
        byte_chunk = BLOCK_SAMPLES * 4
        stdout = proc.stdout
        if stdout is None:
            return
        while True:
            raw = stdout.read(byte_chunk)
            if not raw or len(raw) < 4:
                break
            n = len(raw) // 4
            arr = np.frombuffer(raw[: n * 4], dtype=np.float32).copy()
            rms = float(np.sqrt(np.mean(arr ** 2)))
            peak = float(np.max(np.abs(arr)))
            rms_db = round(audio_qa.db(rms), 1)
            peak_db = round(audio_qa.db(peak), 1)
            clip = peak >= 0.99

            plosive_now = False
            if len(arr) == BLOCK_SAMPLES and peak > 0.02:
                spec = np.abs(np.fft.rfft(arr * self._hann, n=self._nfft))
                sub_rms = float(np.sqrt(np.mean(spec[self._sub_mask] ** 2))) / (BLOCK_SAMPLES * 0.5)
                mid_rms = float(np.sqrt(np.mean(spec[self._mid_mask] ** 2))) / (BLOCK_SAMPLES * 0.5)
                sub_db = audio_qa.db(sub_rms)
                mid_db = audio_qa.db(mid_rms)
                if sub_db > -25.0 and (sub_db - mid_db) > 3.5:
                    plosive_now = True

            with self._lock:
                if proc is not self._proc or not self._running:
                    break
                if self._recording:
                    self._chunks.append(arr)
                    elapsed = round(time.monotonic() - self._rec_started_at, 2)
                else:
                    elapsed = 0.0
                self._meter.update({
                    "active": True,
                    "recording": self._recording,
                    "rms_db": rms_db,
                    "peak_db": peak_db,
                    "clip": clip,
                    "plosive_now": plosive_now,
                    "rec_elapsed_s": elapsed,
                })

        with self._lock:
            if proc is self._proc:
                err_txt = ""
                try:
                    if proc.stderr:
                        err_txt = proc.stderr.read().decode("utf-8", "replace").strip()
                except Exception:
                    pass
                self._running = False
                self._recording = False
                self._meter["active"] = False
                self._meter["recording"] = False
                if err_txt:
                    self._meter["error"] = err_txt[:200]

    def set_monitor(self, enabled: bool, device: str | None = None) -> dict[str, Any]:
        with self._lock:
            if enabled:
                self._start_stream_locked(device)
            else:
                if not self._recording:
                    self._stop_stream_locked()
            return dict(self._meter)

    def start_recording(self, device: str | None = None) -> dict[str, Any]:
        with self._lock:
            self._start_stream_locked(device)
            self._chunks = []
            self._recording = True
            self._rec_started_at = time.monotonic()
            self._meter["recording"] = True
            self._meter["rec_elapsed_s"] = 0.0
            return dict(self._meter)

    def stop_recording(self, keep_monitor: bool = True) -> np.ndarray:
        with self._lock:
            self._recording = False
            chunks = self._chunks
            self._chunks = []
            self._meter["recording"] = False
            self._meter["rec_elapsed_s"] = 0.0
            if not keep_monitor:
                self._stop_stream_locked()
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks)

    def get_meter(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._meter)


class StudioStore:
    """Manages prompt library, accepted takes, skipped IDs, and Day-1 calibration baseline."""

    def __init__(self) -> None:
        self.prompts: list[dict[str, Any]] = []
        self.by_id: dict[str, dict[str, Any]] = {}
        self.takes: dict[str, dict[str, Any]] = {}
        self.skipped: set[str] = set()
        self.reload()

    def reload(self) -> None:
        self.prompts = []
        self.by_id = {}
        if PROMPTS_FILE.is_file():
            for line in PROMPTS_FILE.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                self.prompts.append(rec)
                self.by_id[rec["id"]] = rec

        self.takes = {}
        if TAKES_FILE.is_file():
            for line in TAKES_FILE.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                self.takes[rec["id"]] = rec

        self.skipped = set()
        if SKIPPED_FILE.is_file():
            try:
                self.skipped = set(json.loads(SKIPPED_FILE.read_text(encoding="utf-8")))
            except Exception:
                self.skipped = set()

    def save_take(self, record: dict[str, Any]) -> None:
        self.takes[record["id"]] = record
        self.skipped.discard(record["id"])
        self._flush_takes()
        self._flush_skipped()

    def mark_skipped(self, prompt_id: str) -> None:
        self.skipped.add(prompt_id)
        self._flush_skipped()

    def update_prompt_text(self, prompt_id: str, new_text: str) -> dict[str, Any]:
        prompt = self.by_id.get(prompt_id)
        if not prompt:
            raise KeyError(prompt_id)
        cleaned = " ".join(new_text.strip().split())
        if not cleaned:
            raise ValueError("Empty prompt text")
        prompt["text"] = cleaned
        prompt["word_count"] = len(cleaned.split())
        prompt["est_sec"] = round(max(2.0, prompt["word_count"] * 0.48), 1)
        self._flush_prompts()
        # Also keep matching batch file in sync if present
        batch = int(prompt.get("batch", 0))
        if batch > 0:
            bp = ROOT / "prompts" / f"batch_{batch:02d}.jsonl"
            if bp.is_file():
                tmp = bp.with_suffix(".tmp")
                with tmp.open("w", encoding="utf-8") as f:
                    for rec in self.prompts:
                        if rec.get("batch") == batch:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                tmp.replace(bp)
        return prompt

    def _flush_prompts(self) -> None:
        tmp = PROMPTS_FILE.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for rec in self.prompts:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp.replace(PROMPTS_FILE)

    def _flush_takes(self) -> None:
        tmp = TAKES_FILE.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for rec in self.takes.values():
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp.replace(TAKES_FILE)

    def _flush_skipped(self) -> None:
        SKIPPED_FILE.write_text(json.dumps(sorted(self.skipped), indent=2) + "\n", encoding="utf-8")

    def stats(self) -> dict[str, Any]:
        total_prompts = sum(1 for p in self.prompts if p.get("batch", 0) > 0)
        accepted = [t for pid, t in self.takes.items() if pid != "cal_0001"]
        net_speech_s = round(sum(float(t.get("qa", {}).get("speech_s", 0.0)) for t in accepted), 1)
        by_style: dict[str, int] = {}
        style_sec: dict[str, float] = {}
        for t in accepted:
            st = t.get("style", "warm")
            by_style[st] = by_style.get(st, 0) + 1
            style_sec[st] = round(style_sec.get(st, 0.0) + float(t.get("qa", {}).get("speech_s", 0.0)), 1)
        baseline = None
        if BASELINE_FILE.is_file():
            try:
                baseline = json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
            except Exception:
                baseline = None
        return {
            "total_prompts": total_prompts,
            "recorded_count": len(accepted),
            "skipped_count": len(self.skipped),
            "net_speech_s": net_speech_s,
            "net_speech_min": round(net_speech_s / 60.0, 1),
            "by_style": by_style,
            "style_sec": style_sec,
            "has_baseline": baseline is not None,
            "baseline": baseline,
        }


app = FastAPI(title="Turkmen TTS Studio")
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")
engine = AudioCaptureEngine()
store = StudioStore()


class MonitorReq(BaseModel):
    enabled: bool
    device: str | None = None


class StartRecReq(BaseModel):
    prompt_id: str
    device: str | None = None


class StopRecReq(BaseModel):
    prompt_id: str
    run_asr: bool = True
    keep_monitor: bool = True


class AcceptReq(BaseModel):
    prompt_id: str
    qa: dict[str, Any]
    asr: dict[str, Any] | None = None


class SkipReq(BaseModel):
    prompt_id: str


class EditPromptReq(BaseModel):
    prompt_id: str
    text: str


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((ROOT / "static" / "index.html").read_text(encoding="utf-8"))


@app.get("/api/init")
def api_init() -> dict[str, Any]:
    store.reload()
    return {
        "sources": list_pipewire_sources(),
        "stats": store.stats(),
        "prompts": store.prompts,
        "recorded_ids": sorted(store.takes.keys()),
        "skipped_ids": sorted(store.skipped),
        "takes": store.takes,
    }


@app.get("/api/meter")
def api_meter() -> dict[str, Any]:
    return engine.get_meter()


@app.post("/api/monitor")
def api_monitor(req: MonitorReq) -> dict[str, Any]:
    return engine.set_monitor(req.enabled, req.device)


@app.post("/api/record/start")
def api_record_start(req: StartRecReq) -> dict[str, Any]:
    if req.prompt_id not in store.by_id:
        raise HTTPException(status_code=404, detail="Unknown prompt_id")
    return engine.start_recording(req.device)


@app.post("/api/record/stop")
def api_record_stop(req: StopRecReq) -> dict[str, Any]:
    prompt = store.by_id.get(req.prompt_id)
    if not prompt:
        raise HTTPException(status_code=404, detail="Unknown prompt_id")
    samples = engine.stop_recording(keep_monitor=req.keep_monitor)
    draft_path = DRAFT_DIR / f"{req.prompt_id}.wav"
    if len(samples) == 0:
        return {
            "ok": False,
            "qa": {"ok": False, "status": "fail", "errors": ["Boş ýazgy — mikrofon saýlawyny barla."], "warnings": []},
            "asr": {"available": False},
            "calibration": None,
            "audio_url": None,
        }
    audio_qa.write_wav_pcm24(draft_path, SAMPLE_RATE, samples)
    qa = audio_qa.analyze_acoustics(draft_path, expected_text=prompt["text"])
    asr = audio_qa.verify_with_asr(draft_path, prompt["text"]) if req.run_asr else {"available": False, "skipped": True}

    cal_cmp = None
    if req.prompt_id == "cal_0001" and BASELINE_FILE.is_file():
        try:
            base = json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
            cal_cmp = audio_qa.compare_calibration(qa, base)
        except Exception:
            cal_cmp = None

    return {
        "ok": True,
        "qa": qa,
        "asr": asr,
        "calibration": cal_cmp,
        "audio_url": f"/api/audio/draft/{req.prompt_id}?t={int(time.time() * 1000)}",
    }


@app.post("/api/accept")
def api_accept(req: AcceptReq) -> dict[str, Any]:
    prompt = store.by_id.get(req.prompt_id)
    if not prompt:
        raise HTTPException(status_code=404, detail="Unknown prompt_id")
    draft_path = DRAFT_DIR / f"{req.prompt_id}.wav"
    if not draft_path.is_file():
        raise HTTPException(status_code=400, detail="No draft recording found for this prompt")

    if req.prompt_id == "cal_0001":
        ts = time.strftime("%Y%m%d_%H%M%S")
        dest = CAL_DIR / f"cal_{ts}.wav"
        dest.write_bytes(draft_path.read_bytes())
        if not BASELINE_FILE.is_file():
            BASELINE_FILE.write_text(json.dumps({
                "recorded_at": ts,
                "wav": str(dest),
                "speech_rms_db": req.qa.get("speech_rms_db"),
                "noise_floor_db": req.qa.get("noise_floor_db"),
                "spectral_tilt_db": req.qa.get("spectral_tilt_db"),
                "peak_db": req.qa.get("peak_db"),
            }, indent=2) + "\n", encoding="utf-8")
        return {"ok": True, "stats": store.stats(), "baseline_saved": True}

    dest = RAW_DIR / f"{req.prompt_id}.wav"
    draft_path.replace(dest)
    rec = {
        "id": prompt["id"],
        "batch": prompt["batch"],
        "style": prompt["style"],
        "style_id": prompt["style_id"],
        "text": prompt["text"],
        "wav_48k": str(dest.relative_to(ROOT)),
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "qa": req.qa,
        "asr": req.asr,
    }
    store.save_take(rec)
    return {"ok": True, "take": rec, "stats": store.stats()}


@app.post("/api/skip")
def api_skip(req: SkipReq) -> dict[str, Any]:
    store.mark_skipped(req.prompt_id)
    return {"ok": True, "stats": store.stats()}


@app.post("/api/prompt/edit")
def api_prompt_edit(req: EditPromptReq) -> dict[str, Any]:
    try:
        updated = store.update_prompt_text(req.prompt_id, req.text)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown prompt_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "prompt": updated}


@app.get("/api/audio/{kind}/{prompt_id}")
def api_audio(kind: str, prompt_id: str) -> FileResponse:
    if not prompt_id.replace("_", "").isalnum():
        raise HTTPException(status_code=400, detail="Invalid prompt_id")
    if kind == "draft":
        p = DRAFT_DIR / f"{prompt_id}.wav"
    elif kind == "raw":
        p = RAW_DIR / f"{prompt_id}.wav"
    else:
        raise HTTPException(status_code=400, detail="Invalid audio kind")
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Audio not found")
    return FileResponse(str(p), media_type="audio/wav")


@app.post("/api/export")
def api_export() -> JSONResponse:
    """Trigger dataset export (Piper + Matcha + Universal 24k)."""
    py = os.getenv("TTS_STUDIO_PYTHON", sys.executable)
    proc = subprocess.run(
        [py, str(ROOT / "export_dataset.py")],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        return JSONResponse({"ok": False, "error": proc.stderr[-500:]}, status_code=500)
    return JSONResponse({"ok": True, "output": proc.stdout})


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("TTS_STUDIO_PORT", "8787"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
