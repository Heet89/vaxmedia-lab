#!/usr/bin/env bash
# Fast single-command Google Colab environment setup for Phase 0 (IndicF5 + ECAPA-TDNN).
# Creates /content/vax_env with uv + Python 3.10 and pinned compatible dependencies.

set -euo pipefail

ENV_DIR="${VAX_ENV_DIR:-/content/vax_env}"
FORCE_REBUILD="${1:-}"

if [[ -x "${ENV_DIR}/bin/python" && "${FORCE_REBUILD}" != "--force" ]]; then
  if "${ENV_DIR}/bin/python" -c "import torch, transformers, f5_tts, speechbrain, soundfile, numpy" >/dev/null 2>&1; then
    if ! "${ENV_DIR}/bin/python" -c "import pystoi" >/dev/null 2>&1; then
      echo "[colab_setup] Installing lightweight metric package pystoi (--no-deps to preserve all pins)..."
      uv pip install --python "${ENV_DIR}/bin/python" --no-deps "pystoi"
    fi
    echo "[colab_setup] Existing environment at ${ENV_DIR} is ready (pass --force to rebuild)."
    exit 0
  fi
fi

echo "[colab_setup] Ensuring ffmpeg and uv are installed..."
if ! command -v ffmpeg >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq ffmpeg
fi

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install -q uv
fi

echo "[colab_setup] Creating Python 3.10 virtual environment at ${ENV_DIR} ..."
uv venv --clear "${ENV_DIR}" --python 3.10

echo "[colab_setup] Installing packages into ${ENV_DIR} ..."
uv pip install --python "${ENV_DIR}/bin/python" \
  "numpy==1.26.4" \
  "torch==2.6.0" \
  "torchaudio==2.6.0" \
  "f5-tts==1.2.0" \
  "speechbrain>=1.0.0" \
  "transformers==4.49.0" \
  "huggingface_hub<1.0.0" \
  "soundfile" \
  "scipy" \
  "pystoi" \
  "imageio-ffmpeg"

# Remove torchcodec if pulled by f5-tts==1.2.0 so torchaudio uses soundfile cleanly on Colab FFmpeg 4.x
uv pip uninstall --python "${ENV_DIR}/bin/python" torchcodec >/dev/null 2>&1 || true

echo "[colab_setup] Verifying installation..."
MPLBACKEND=Agg "${ENV_DIR}/bin/python" -c "
import numpy, torch, transformers, f5_tts, speechbrain, soundfile, pystoi
print('  Python       :', '${ENV_DIR}/bin/python')
print('  NumPy        :', numpy.__version__)
print('  PyTorch      :', torch.__version__, '| CUDA:', torch.cuda.is_available())
print('  Transformers :', transformers.__version__)
print('  SoundFile    :', soundfile.__version__)
"
echo "[colab_setup] Done! Run scripts with: ${ENV_DIR}/bin/python phase0/test_indic.py"
