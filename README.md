# vaxmedia-lab

Speaker verification and Indian-accent-friendly zero-shot voice cloning benchmark scripts.

## Phase 0 Gate 2 — Black-Box Voice Shield Benchmark (`WavLM` -> `F5-TTS` + `ECAPA-TDNN`)

1-line Google Colab runner (mounts `/content/drive/MyDrive/vaxmedia_data`, ensures `pystoi` in `/content/vax_env` without touching pinned packages, runs 2-stage T4-safe shield + equal-SNR control + F5-TTS cloning + ECAPA evaluation, and saves results & WhatsApp-ready WAVs to `/content/drive/MyDrive/vaxmedia_outputs/gate2`):

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/gate2_shield_benchmark.py --input_dir /content/drive/MyDrive/vaxmedia_data --output_dir /content/drive/MyDrive/vaxmedia_outputs/gate2")
```

Optional tuning flags for `phase0/gate2_shield_benchmark.py`:
- `--eps 0.015` (perturbation budget), `--steps 60`, `--lr 0.002`, `--nfe_step 32` (use `64` for HQ F5-TTS), `--dry_run` (CPU self-test).
- Exports `<stem>_shielded.wav` and `<stem>_noise_ctrl.wav` (matched within `<= 0.1 dB` SNR) to `gate2_whatsapp_ready/` for Gate 3 live WhatsApp compression testing.

---

## Phase 0 Gate 1 — Google Colab Quick Runner (`ai4bharat/IndicF5` + ECAPA-TDNN)

Store your Hugging Face token in Colab Secrets as `HF_TOKEN` (after accepting the gated license at `https://huggingface.co/ai4bharat/IndicF5`), place your `.ogg` / `.wav` clips in `/content/drive/MyDrive/vaxmedia_data`, and run this 5-line cell:

```python
from google.colab import drive, userdata; import os
drive.mount("/content/drive")
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")  # or replace with "hf_..."
!git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab
!cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/test_indic.py --input_dir /content/drive/MyDrive/vaxmedia_data --output_dir ./outputs
```

### Phase 0 files
- `phase0/colab_setup.sh` — Single-command `uv` setup building `/content/vax_env` (Python 3.10, `numpy==1.26.4`, `f5-tts==1.2.0`, `speechbrain`, `transformers==4.49.0`, `soundfile`); skips reinstall automatically if `/content/vax_env` is already ready.
- `phase0/test_indic.py` — Sets `os.environ["MPLBACKEND"] = "Agg"` before imports, loads `ai4bharat/IndicF5` with `low_cpu_mem_usage=False, device_map=None` + explicit `.to("cuda")`, reads `HF_TOKEN`, clones the Hindi benchmark sentence across every `.ogg`/`.wav` in `--input_dir`, and prints + saves the ECAPA-TDNN cosine similarity table (`indic_results.csv`) in `--output_dir`.

---

## Local / General Benchmark (`run_test.py`)

1. **GPU Check** — Detects CUDA / MPS / CPU, prints PyTorch version and GPU specs (VRAM, device count).
2. **ECAPA-TDNN Speaker Verification** — Auto-installs `speechbrain` if missing (unless `--no-install` is passed), loads `speechbrain/spkrec-ecapa-voxceleb` (using `LocalStrategy.COPY` for Windows compatibility), converts `.ogg`/Opus files in `./data/` to 16 kHz mono WAV via `ffmpeg`/`imageio-ffmpeg`, and computes cosine similarity for:
   - **Same-speaker baseline** (pairs of clips for the same speaker, or non-overlapping first half vs second half when only one clip exists)
   - **Different-speaker comparisons** (all cross-speaker pairs, highlighting `jyot` vs `raj`)
3. **Zero-Shot Voice Cloning** — Tries backends in order (or choose with `--backend`):
   - `ai4bharat/IndicF5` (gated HF repo; accept license and run `huggingface-cli login`)
   - `f5-tts` (`F5TTS_v1_Base`)
   - `coqui-tts` XTTS-v2 fallback (`language="hi"` with proper Devanagari Hindi)
4. **Outputs** — Saves all cloned `.wav` files and `results.csv` (including cloned-vs-real ECAPA-TDNN cosine similarity) into `./outputs/`.

### Data layout

Place reference audio clips in `./data/` using the `<speaker>_<label>.<ext>` naming convention (e.g., `jyot_real.ogg`, `raj_real.ogg`, `ap_real.ogg`).

For best F5-TTS / IndicF5 cloning fidelity, optionally add a matching UTF-8 transcript file next to each clip (e.g., `data/jyot_real.txt`).

### Usage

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
