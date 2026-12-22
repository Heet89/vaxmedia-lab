# vaxmedia-lab

Speaker verification and Indian-accent-friendly zero-shot voice cloning benchmark script.

## What `run_test.py` does

1. **GPU Check** — Detects CUDA / MPS / CPU, prints PyTorch version and GPU specs (VRAM, device count).
2. **ECAPA-TDNN Speaker Verification** — Auto-installs `speechbrain` if missing (unless `--no-install` is passed), loads `speechbrain/spkrec-ecapa-voxceleb` (using `LocalStrategy.COPY` for Windows compatibility), converts `.ogg`/Opus files in `./data/` to 16 kHz mono WAV via `ffmpeg`/`imageio-ffmpeg`, and computes cosine similarity for:
   - **Same-speaker baseline** (pairs of clips for the same speaker, or non-overlapping first half vs second half when only one clip exists)
   - **Different-speaker comparisons** (all cross-speaker pairs, highlighting `jyot` vs `raj`)
3. **Zero-Shot Voice Cloning** — Tries backends in order (or choose with `--backend`):
   - `ai4bharat/IndicF5` (gated HF repo; accept license and run `huggingface-cli login`)
   - `f5-tts` (`F5TTS_v1_Base`)
   - `coqui-tts` XTTS-v2 fallback (`language="hi"` with proper Devanagari Hindi)
4. **Outputs** — Saves all cloned `.wav` files and `results.csv` (including cloned-vs-real ECAPA-TDNN cosine similarity) into `./outputs/`.

## Data layout

Place reference audio clips in `./data/` using the `<speaker>_<label>.<ext>` naming convention (e.g., `jyot_real.ogg`, `raj_real.ogg`, `ap_real.ogg`).

For best F5-TTS / IndicF5 cloning fidelity, optionally add a matching UTF-8 transcript file next to each clip (e.g., `data/jyot_real.txt`).

## Usage

```bash
pip install -r requirements.txt
python run_test.py
```

Common flags:

```bash
python run_test.py --backend auto          # Try IndicF5 -> F5-TTS -> XTTS-v2
python run_test.py --backend f5tts         # Force F5-TTS
python run_test.py --backend xtts          # Force XTTS-v2 (Devanagari Hindi)
python run_test.py --skip-cloning          # Run GPU check + ECAPA-TDNN similarity only
python run_test.py --no-install            # Do not auto-install missing Python packages
python run_test.py --accept-coqui-tos      # Set COQUI_TOS_AGREED=1 for XTTS-v2
```

For IndicF5 on Hugging Face, run `huggingface-cli login` (or set `HF_TOKEN`) after accepting the model terms at `https://huggingface.co/ai4bharat/IndicF5`.
