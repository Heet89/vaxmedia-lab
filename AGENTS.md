# VaxMedia Lab — Permanent Workspace & Engineering Rules (`AGENTS.md`)

All contributors and coding agents working in `vaxmedia-lab` MUST enforce these six invariants across every script, setup file, and commit:

## 1. Pinned `/content/vax_env` Environment Integrity
- **Never** upgrade, downgrade, or unpin the core Colab environment versions:
  - `numpy==1.26.4`
  - `torch==2.6.0`
  - `torchaudio==2.6.0`
  - `f5-tts==1.2.0`
  - `transformers==4.49.0`
- Do **not** clone or auto-install heavy third-party research repositories (`Demucs`, `VocalBridge`, `Timbre`, `AudioSeal`).
- Any new lightweight metric or DSP utility (e.g., `pystoi`, `noisereduce`) must be installed pin-safely via `uv pip install --no-deps <pkg>` after verifying its minimal pure-Python dependencies, followed by an explicit runtime version assertion (`assert numpy.__version__ == "1.26.4"`, etc.).

## 2. Mandatory Headless Matplotlib Guard
- Every Python script MUST set `os.environ["MPLBACKEND"] = "Agg"` unconditionally at the very top of the file **before** importing `matplotlib`, `torch`, `torchaudio`, `transformers`, `speechbrain`, `f5_tts`, or `noisereduce` so child venv invocations inside Google Colab never crash on `matplotlib_inline`.

## 3. Strict Black-Box Separation (Zero White-Box Cheating)
- Adversarial shield optimization (PGD / EOT) may only access approved black-box surrogates (e.g., `microsoft/wavlm-base-plus-sv` + pure-PyTorch signal features).
- Held-out evaluators — **`F5-TTS` (`F5TTS_v1_Base`)** and **`ECAPA-TDNN` (`speechbrain/spkrec-ecapa-voxceleb`)** — must **never** appear in optimization loops, loss functions, or gradient graphs.

## 4. Sequential Tesla T4 (15 GB VRAM) Lifecycle
- Only **one** heavy GPU model may reside in VRAM at a time (e.g., Stage A Surrogate/Purifier -> teardown -> Stage B `F5-TTS` -> teardown -> Stage C `ECAPA-TDNN` -> teardown).
- Every GPU stage MUST explicitly delete model references and flush allocator caches (`del model`, `gc.collect()`, `torch.cuda.empty_cache()`).

## 5. Honest Reporting & Fail-Loud Hygiene
- **Fail loudly** on missing input files, failed model downloads, broken ffmpeg filters, or missing packages. Never emit silent mock, placeholder, or random cosine similarity scores.
- Never label local codec simulations (`SIMULATED_OPUS_16K` / `SIMULATED_OPUS_24K`) as `REAL_WHATSAPP`. Verdicts derived solely from simulated Opus must carry an explicit `PRELIMINARY (SIMULATED OPUS ONLY — NOT REAL WHATSAPP PROOF)` prefix.
- All benchmark scripts must accept `--seed` (default `42`) for reproducibility and emit `run_manifest.json` capturing commit hash, CLI flags, GPU specs, and package versions.

## 6. Pre-Push Validation & Git Hygiene
- Before committing or pushing:
  1. `python -m py_compile` must pass across all Python files (`run_test.py` and `phase0/*.py`).
  2. Every modified or new benchmark script must pass its `--dry_run` verification check on CPU, and temporary dry-run directories must be deleted afterward.
- Shell scripts (`*.sh`) must retain LF line endings per `.gitattributes`.
- `data/*`, `*.ogg`, `outputs/*`, and `pretrained_models/` must remain untracked in `.gitignore` and never be committed.
