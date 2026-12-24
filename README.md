# Turkmen TTS Studio

Browser-based 48 kHz voice recording studio and dataset export pipeline for building a single-speaker, multi-style Turkmen TTS corpus targeting **Piper VITS** and **Matcha-TTS** (plus a universal 24 kHz export).

This repository contains the studio tooling and prompt packs only. **No audio recordings, studio takes, or exported datasets are included.**

## Contents

| File / folder | Purpose |
|---|---|
| `studio_server.py` | Local FastAPI server: prompt queue, live metering, recording control, takes/calibration state |
| `static/index.html` | Studio web UI (single-page, no external assets) |
| `audio_qa.py` | Acoustic QA: no-pop/plosive detection, calibration drift check, optional ASR transcript verification (CER/WER) |
| `build_prompts.py` | Builds the emotion-tagged, diphone-balanced prompt packs |
| `prompts/` | 1,560 prompts + 1 calibration line across five styles, split into four batches, plus `summary.json` |
| `export_dataset.py` | Clean/trim/normalize takes, resample, and make stratified train/val exports |
| `piper_phonemizer_tk.py` | Turkmen G2P → IPA phonemizer backed by RHVoice FSTs, with deterministic fallback |
| `start_studio.sh` | Launcher script |

## Requirements

- Linux with PipeWire or PulseAudio (`parecord`) and a 48 kHz-capable capture device
- Python 3.10+
- Python packages: `fastapi`, `uvicorn`, `numpy`, `pydantic`
- `ffmpeg` on `PATH` (ASR clip conversion and dataset export)
- Optional: a local Turkmen ASR socket for transcript verification
- Optional: RHVoice Turkmen FST data at `~/.local/opt/rhvoice/` for the full G2P path; without it `piper_phonemizer_tk.py` falls back to deterministic Turkmen letter-to-IPA rules

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install fastapi uvicorn numpy pydantic
```

## Quick start

```bash
./start_studio.sh
# open http://127.0.0.1:8787
```

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `TTS_STUDIO_PORT` | `8787` | Local server port (binds `127.0.0.1`) |
| `TTS_STUDIO_PYTHON` | `python3` in `start_studio.sh` / current interpreter in server | Python used when the UI triggers `export_dataset.py` |
| `SES_ASR_SOCKET` | `~/.cache/ses-agent/asr.sock` | Optional resident ASR worker socket for transcript QA |
| `TTS_CV_MANIFEST` | `./data/common_voice_27.jsonl` | Source manifest for `build_prompts.py` only |
| `TTS_EMO_MANIFEST` | `./data/turkmen_emotions.jsonl` | Source manifest for `build_prompts.py` only |

## Recording and export

- Raw studio takes, drafts, calibration data, and `takes.jsonl` are written under `recordings/` (git-ignored).
- `export_dataset.py` writes training-ready datasets under `exports/` (git-ignored):
  - Piper / Matcha-TTS at 22,050 Hz 16-bit mono
  - Universal 24,000 Hz 16-bit mono
- Processing includes DC removal, phase-clean 85 Hz high-pass, uniform silence trimming with 100 ms lead / 150 ms tail padding, −18 LUFS normalization, and a stratified train/validation split across all five styles.

## Prompt corpus

`prompts/` is pre-generated and ready to use:

- `master_prompts.jsonl` — 1,561 lines: one daily calibration prompt plus 1,560 prompts
- `batch_01.jsonl` … `batch_04.jsonl` — 500 / 500 / 500 / 60 prompts
- `summary.json` — counts and style/phoneme coverage stats
- Styles: `warm`, `cheerful`, `empathetic`, `serious`, `surprised`

To regenerate prompts from local manifests, place `common_voice_27.jsonl` and `turkmen_emotions.jsonl` under `data/` (or set `TTS_CV_MANIFEST` / `TTS_EMO_MANIFEST`) and run `python3 build_prompts.py`. `prompts/` contains text only and no personal data.

## License & Prompt Provenance

- **Code & tooling** (`studio_server.py`, `static/`, `audio_qa.py`, `export_dataset.py`, `piper_phonemizer_tk.py`, `build_prompts.py`, `start_studio.sh`) is licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE). Copyright 2026 Mawy Labs contributors.
- **Prompt text** in `prompts/` (1,560 prompts + 1 daily calibration line) comes from three sources:
  - **155 curated prompts + 1 calibration line** — original Turkmen text written by Mawy Labs contributors, included under Apache-2.0.
  - **1,264 sentences from Mozilla Common Voice 27 (Turkmen)** — CC0 1.0 public-domain dedication.
  - **141 emotion-tagged sentences** — cleaned sentence splits of `given_line` texts from **Basis Global Emotions (`tk-TM`)**, published by Basis. These are **not** CC0 and **not** covered by Apache-2.0; they remain subject to the [Basis Data License 1.0](https://huggingface.co/datasets/basis-ai/basis-global-emotions/blob/main/LICENSE), which permits research and commercial model training but restricts redistribution of source line texts. Obtain any required access or license directly from Basis. Attribution: "Developed using Basis Global Emotions, published by Basis."

No audio recordings, studio takes, exported datasets, local source manifests, or RHVoice `.fst`/dictionary data are included in this repository. Questions about licensing or provenance are welcome in [Mawy Labs Discussions](https://github.com/orgs/mawy-labs/discussions).

## Notes

- Proprietary RHVoice Turkmen language data (`.fst` files / dictionary) is **not** bundled; supply it locally if you want long-vowel expansion.
- `recordings/`, `exports/`, `__pycache__/`, virtual environments, and `data/` are excluded via `.gitignore`.
- Part of Mawy Labs open speech research · [mawylabs.com](https://mawylabs.com)
