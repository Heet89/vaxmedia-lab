#!/usr/bin/env bash
# Fast single-command Google Colab environment setup for Phase 0 (Gates 1 - 4).
# Creates /content/vax_env with uv + Python 3.10 and strictly preserves all pinned versions:
#   numpy==1.26.4, torch==2.6.0, torchaudio==2.6.0, f5-tts==1.2.0, transformers==4.49.0

set -euo pipefail

ENV_DIR="${VAX_ENV_DIR:-/content/vax_env}"
FORCE_REBUILD="${1:-}"

ensure_pin_safe_extras() {
  local py="${ENV_DIR}/bin/python"
  if ! "${py}" -c "import pystoi" >/dev/null 2>&1; then
    echo "[colab_setup] Installing lightweight metric package pystoi (--no-deps)..."
    uv pip install --python "${py}" --no-deps "pystoi"
  fi
  for pure_dep in joblib tqdm; do
    if ! "${py}" -c "import ${pure_dep}" >/dev/null 2>&1; then
      echo "[colab_setup] Installing missing pure-Python dependency ${pure_dep} (--no-deps)..."
      uv pip install --python "${py}" --no-deps "${pure_dep}"
    fi
  done
  if ! "${py}" -c "import noisereduce" >/dev/null 2>&1; then
    echo "[colab_setup] Installing classical spectral denoiser noisereduce (--no-deps)..."
    uv pip install --python "${py}" --no-deps "noisereduce"
  fi

  MPLBACKEND=Agg "${py}" -c "
import noisereduce, pystoi, numpy, torch, torchaudio, transformers
assert numpy.__version__ == '1.26.4', f'NumPy pin broken: {numpy.__version__}'
assert torch.__version__.startswith('2.6.0'), f'Torch pin broken: {torch.__version__}'
assert torchaudio.__version__.startswith('2.6.0'), f'Torchaudio pin broken: {torchaudio.__version__}'
assert transformers.__version__ == '4.49.0', f'Transformers pin broken: {transformers.__version__}'
"
}

echo "[colab_setup] Checking ffmpeg / ffprobe and uv..."
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq ffmpeg
  fi
fi

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install -q uv
fi

if [[ -x "${ENV_DIR}/bin/python" && "${FORCE_REBUILD}" != "--force" ]]; then
  if MPLBACKEND=Agg "${ENV_DIR}/bin/python" -c "import torch, transformers, f5_tts, speechbrain, soundfile, numpy" >/dev/null 2>&1; then
    ensure_pin_safe_extras
    echo "[colab_setup] Existing environment at ${ENV_DIR} verified & pin-checked (pass --force to rebuild)."
    exit 0
  fi
fi

echo "[colab_setup] Creating Python 3.10 virtual environment at ${ENV_DIR} ..."
uv venv --clear "${ENV_DIR}" --python 3.10

echo "[colab_setup] Installing pinned core packages into ${ENV_DIR} ..."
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
  "imageio-ffmpeg"

# Remove torchcodec if pulled by f5-tts==1.2.0 so torchaudio uses soundfile cleanly on Colab FFmpeg 4.x
uv pip uninstall --python "${ENV_DIR}/bin/python" torchcodec >/dev/null 2>&1 || true

# Install pin-safe lightweight evaluation packages (--no-deps) and assert exact version pins
ensure_pin_safe_extras

echo "[colab_setup] Verifying installation & media binaries..."
MPLBACKEND=Agg "${ENV_DIR}/bin/python" -c "
import shutil, numpy, torch, torchaudio, transformers, f5_tts, speechbrain, soundfile, pystoi, noisereduce
assert numpy.__version__ == '1.26.4'
print('  Python       :', '${ENV_DIR}/bin/python')
print('  NumPy        :', numpy.__version__)
print('  PyTorch      :', torch.__version__, '| Torchaudio:', torchaudio.__version__, '| CUDA:', torch.cuda.is_available())
print('  Transformers :', transformers.__version__)
print('  SoundFile    :', soundfile.__version__)
print('  noisereduce  : OK | pystoi: OK')
print('  ffmpeg       :', shutil.which('ffmpeg') or 'via imageio-ffmpeg')
print('  ffprobe      :', shutil.which('ffprobe') or 'ffmpeg stderr fallback')
"
echo "[colab_setup] Done! Environment ${ENV_DIR} is ready for Phase 0 Gates 1 - 4."
