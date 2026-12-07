#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="$HOME/.venvs/stem2yamahasx"
ARCH="$(uname -m)"

if [ ! -d "$VENV_DIR" ]; then
  echo "[Stem2YamahaSX Studio] Creating Python virtual environment at $VENV_DIR..."
  mkdir -p "$(dirname "$VENV_DIR")"
  python3 -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

# Only run pip install if core packages are missing (keeps offline launches instant)
if ! python3 -c "import fastapi, uvicorn, librosa, soundfile, scipy, numpy, sklearn, mido" 2>/dev/null; then
  echo "[Stem2YamahaSX Studio] Installing dependencies for $ARCH..."
  pip install --upgrade pip -q
  if [ "$ARCH" = "arm64" ]; then
    pip install --only-binary=:all: -r requirements.txt -q || pip install -r requirements.txt -q
  else
    echo "[Stem2YamahaSX Studio] Intel macOS detected — installing core DSP + Web UI packages (skipping Apple Silicon MPS ML packages)..."
    pip install --only-binary=:all: \
      "fastapi>=0.110.0" "uvicorn[standard]>=0.27.0" "python-multipart>=0.0.9" \
      "librosa>=0.10.1" "soundfile>=0.12.1" "scipy>=1.11.0" \
      "numpy>=1.24.0" "scikit-learn>=1.3.0" "mido>=1.3.0" -q
  fi
fi

echo "[Stem2YamahaSX Studio] Starting server at http://127.0.0.1:8000 ..."
(sleep 1.5 && open "http://127.0.0.1:8000") &
uvicorn server:app --host 127.0.0.1 --port 8000
