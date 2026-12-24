#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${TTS_STUDIO_PYTHON:-python3}"
PORT="${TTS_STUDIO_PORT:-8787}"

export SES_ASR_SOCKET="${SES_ASR_SOCKET:-$HOME/.cache/ses-agent/asr.sock}"
export TTS_STUDIO_PORT="$PORT"

echo "Starting Turkmen TTS Studio on localhost:${PORT}"
exec "$PY" "$DIR/studio_server.py"
