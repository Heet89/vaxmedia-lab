#!/usr/bin/env bash
# Isolated 2nd Held-Out Cloner Setup (`phase0/colab_setup_cloner2.sh`).
# Creates a completely SEPARATE virtual environment at /content/cloner2_env for Coqui XTTS-v2
# Stage 1 cloning (`phase0/eval_cloner2_xtts.py --stage clone`), leaving /content/vax_env 100% untouched.

set -euo pipefail

CLONER2_ENV_DIR="${CLONER2_ENV_DIR:-/content/cloner2_env}"
VAX_ENV_DIR="${VAX_ENV_DIR:-/content/vax_env}"
FORCE_REBUILD="${1:-}"

assert_vax_env_untouched() {
  if [[ -x "${VAX_ENV_DIR}/bin/python" ]]; then
    MPLBACKEND=Agg "${VAX_ENV_DIR}/bin/python" -c "
import numpy, torch, torchaudio, transformers
assert numpy.__version__ == '1.26.4', f'/content/vax_env NumPy pin altered: {numpy.__version__}'
assert torch.__version__.startswith('2.6.0'), f'/content/vax_env Torch pin altered: {torch.__version__}'
assert torchaudio.__version__.startswith('2.6.0'), f'/content/vax_env Torchaudio pin altered: {torchaudio.__version__}'
assert transformers.__version__ == '4.49.0', f'/content/vax_env Transformers pin altered: {transformers.__version__}'
print('[colab_setup_cloner2] Verified /content/vax_env pins remain 100% untouched.')
"
  fi
}

echo "[colab_setup_cloner2] Checking ffmpeg and uv..."
if ! command -v ffmpeg >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq ffmpeg
  fi
fi

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install -q uv
fi

if [[ "${CLONER2_ENV_DIR}" == "${VAX_ENV_DIR}" ]]; then
  echo "[ERROR] CLONER2_ENV_DIR must NEVER equal VAX_ENV_DIR (${VAX_ENV_DIR}). Aborting." >&2
  exit 1
fi

if [[ -x "${CLONER2_ENV_DIR}/bin/python" && "${FORCE_REBUILD}" != "--force" ]]; then
  if MPLBACKEND=Agg COQUI_TOS_AGREED=1 "${CLONER2_ENV_DIR}/bin/python" -c "from TTS.api import TTS; import torch, soundfile, scipy" >/dev/null 2>&1; then
    assert_vax_env_untouched
    echo "[colab_setup_cloner2] Existing isolated XTTS-v2 env at ${CLONER2_ENV_DIR} verified (pass --force to rebuild)."
    exit 0
  fi
fi

echo "[colab_setup_cloner2] Creating isolated Python 3.10 virtual environment at ${CLONER2_ENV_DIR} ..."
uv venv --clear "${CLONER2_ENV_DIR}" --python 3.10

echo "[colab_setup_cloner2] Installing Coqui XTTS-v2 (coqui-tts) into ${CLONER2_ENV_DIR} ..."
uv pip install --python "${CLONER2_ENV_DIR}/bin/python" \
  "coqui-tts>=0.25.3" \
  "soundfile" \
  "scipy" \
  "imageio-ffmpeg"

# Remove torchcodec if pulled transitively so torchaudio falls back to soundfile cleanly on Colab
uv pip uninstall --python "${CLONER2_ENV_DIR}/bin/python" torchcodec >/dev/null 2>&1 || true

echo "[colab_setup_cloner2] Verifying isolated XTTS-v2 import & /content/vax_env isolation..."
MPLBACKEND=Agg COQUI_TOS_AGREED=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "${CLONER2_ENV_DIR}/bin/python" -c "
from TTS.api import TTS
import torch, transformers, numpy, soundfile
print('  Cloner2 Python      :', '${CLONER2_ENV_DIR}/bin/python')
print('  Cloner2 PyTorch     :', torch.__version__, '| CUDA:', torch.cuda.is_available())
print('  Cloner2 Transformers:', transformers.__version__, '| NumPy:', numpy.__version__)
print('  Coqui TTS API       : OK')
"

assert_vax_env_untouched
echo "[colab_setup_cloner2] Done! Isolated ${CLONER2_ENV_DIR} is ready for --stage clone."
