# vaxmedia-lab

Speaker verification, black-box psychoacoustic voice shielding, real WhatsApp/Opus compression survival, and multi-tier adaptive purifier benchmarks.

> Permanent engineering invariants (pinned `/content/vax_env` versions, `MPLBACKEND="Agg"`, Tesla T4 sequential VRAM teardown, zero white-box leakage, and honest reporting) are documented in [`AGENTS.md`](AGENTS.md).

---

## Phase 0 Gate 2 — Black-Box Voice Shield Benchmark (`WavLM` -> `F5-TTS` + `ECAPA-TDNN`)

1-line Google Colab runner (mounts `/content/drive/MyDrive/vaxmedia_data`, verifies `/content/vax_env` pins, generates shielded + `<= 0.1 dB` equal-SNR noise controls, evaluates held-out `F5-TTS` & `ECAPA-TDNN`, and exports WhatsApp-ready WAVs to `/content/drive/MyDrive/vaxmedia_outputs/gate2/gate2_whatsapp_ready/`):

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/gate2_shield_benchmark.py --input_dir /content/drive/MyDrive/vaxmedia_data --output_dir /content/drive/MyDrive/vaxmedia_outputs/gate2")
```

---

## Phase 0 Gate 3 — Real WhatsApp & Opus Compression Evaluation (`phase0/gate3_whatsapp_eval.py`)

### Option A: Preliminary FFmpeg `libopus` (`16k` + `24k`) Simulation Quick Run
Transcodes Gate 2 WAVs through real `libopus` VoIP (`16k`) and audio (`24k`) profiles, performs `ffprobe` codec audit + FFT cross-correlation lag alignment, and labels results strictly as `SIMULATED_OPUS_16K` / `SIMULATED_OPUS_24K` (`PRELIMINARY` verdict):

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/gate3_whatsapp_eval.py --orig_dir /content/drive/MyDrive/vaxmedia_data --gate2_dir /content/drive/MyDrive/vaxmedia_outputs/gate2 --simulate_opus --output_dir /content/drive/MyDrive/vaxmedia_outputs/gate3_sim")
```

### Option B: Real WhatsApp-Forwarded Clips (`--wa_dir` + optional `--manifest`)
Send the WAVs from `gate2/gate2_whatsapp_ready/` over real WhatsApp, upload the received `.ogg`/`.opus`/`.m4a` clips to `/content/drive/MyDrive/vaxmedia_whatsapp` (either named `<speaker>_shielded.ogg` / `<speaker>_noise_ctrl.ogg`, or mapped via a JSON/CSV `--manifest` so messy `WhatsApp Audio ...ogg` names never need manual renaming):

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/gate3_whatsapp_eval.py --orig_dir /content/drive/MyDrive/vaxmedia_data --gate2_dir /content/drive/MyDrive/vaxmedia_outputs/gate2 --wa_dir /content/drive/MyDrive/vaxmedia_whatsapp --output_dir /content/drive/MyDrive/vaxmedia_outputs/gate3")
```

*(Append `--manifest /content/drive/MyDrive/vaxmedia_whatsapp/manifest.json` if using raw WhatsApp filenames, and `--threshold <EER_FLOAT>` if reporting calibrated Gate 1 Attack Success Rate %.)*

---

## Phase 0 Gate 4 — 3-Tier Adaptive Purifier / Denoiser Survival Benchmark (`phase0/gate4_denoiser_eval.py`)

Runs sequential adaptive purification (`ffmpeg_afftdn`, `noisereduce`, and `speechbrain/metricgan-plus-voicebank`) on Gate 2 shielded clips (or Gate 3 real WhatsApp clips), saves purified WAVs + `F5-TTS` clones to `gate4_audio/` for human listening audits, and reports exact `%` attack recovery & shield survival:

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/gate4_denoiser_eval.py --orig_dir /content/drive/MyDrive/vaxmedia_data --shielded_dir /content/drive/MyDrive/vaxmedia_outputs/gate2/gate2_whatsapp_ready --gate_baseline_csv /content/drive/MyDrive/vaxmedia_outputs/gate2/gate2_results.csv --include_noise_ctrl --output_dir /content/drive/MyDrive/vaxmedia_outputs/gate4")
```

*(Optional flags: `--nr_stationary` for stationary spectral gating, `--purifiers ffmpeg_afftdn,noisereduce,metricgan_plus`, `--dry_run`.)*

---

## Phase 0 Pivot-Proof Utilities (Calibration, WhatsApp Manifest Builder, & Scorecard)

### 1. Gate 1 ECAPA-TDNN EER Threshold Calibration (`phase0/gate1_calibrate.py`)
Computes `eer_threshold`, `roc_auc`, and `separation_gap` for `gate3_whatsapp_eval.py --threshold <val>` (prefers `<speaker>_ref.*` + `<speaker>_real.*` separate-utterance pairs; add `--allow_single_clip_split` only when calibrating on single clips per speaker):

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/gate1_calibrate.py --input_dir /content/drive/MyDrive/vaxmedia_data --allow_single_clip_split --output_dir /content/drive/MyDrive/vaxmedia_outputs/gate1")
```

### 2. Zero-Typo WhatsApp Filename Manifest Builder & Validator (`phase0/prepare_wa_manifest.py`)
Probes raw `WhatsApp Audio ...ogg` files without renaming, writes a `manifest_template.json`, and strictly validates edited mappings (`--validate` exits `1` if any `TODO_...` placeholder or missing file remains):

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("cd /content/vaxmedia-lab && /content/vax_env/bin/python phase0/prepare_wa_manifest.py --wa_dir /content/drive/MyDrive/vaxmedia_whatsapp --speakers ap_real,jyot_real,raj_real --output_manifest /content/drive/MyDrive/vaxmedia_whatsapp/manifest_template.json")
```

*(After filling in `speaker` and `variant`, validate with `--validate` on the same command before passing `--manifest` to `gate3_whatsapp_eval.py`.)*

### 3. Honest Cross-Gate Scorecard & Charts Generator (`phase0/generate_report.py`)
Compiles `PHASE0_REPORT.md` + static PNG charts from whichever Gate 1–4 files exist so far (marking unexecuted gates `PENDING — NOT RUN YET` and strictly separating `REAL_WHATSAPP` vs `SIMULATED_OPUS`):

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("cd /content/vaxmedia-lab && /content/vax_env/bin/python phase0/generate_report.py --gate1_json /content/drive/MyDrive/vaxmedia_outputs/gate1/gate1_threshold.json --gate2_csv /content/drive/MyDrive/vaxmedia_outputs/gate2/gate2_results.csv --gate3_csv /content/drive/MyDrive/vaxmedia_outputs/gate3/gate3_results.csv --gate3_audit_csv /content/drive/MyDrive/vaxmedia_outputs/gate3/gate3_codec_audit.csv --gate4_csv /content/drive/MyDrive/vaxmedia_outputs/gate4/gate4_results.csv --output_dir /content/drive/MyDrive/vaxmedia_outputs/report")
```

---

## Phase 0 Gate 1 — Google Colab Quick Runner (`ai4bharat/IndicF5` + ECAPA-TDNN)

Store your Hugging Face token in Colab Secrets as `HF_TOKEN` (after accepting the gated license at `https://huggingface.co/ai4bharat/IndicF5`), place your `.ogg` / `.wav` clips in `/content/drive/MyDrive/vaxmedia_data`, and run:

```python
from google.colab import drive, userdata; import os
drive.mount("/content/drive")
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")  # or replace with "hf_..."
!git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab
!cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/test_indic.py --input_dir /content/drive/MyDrive/vaxmedia_data --output_dir ./outputs
```

---

## Local / General Benchmark (`run_test.py`)

```bash
pip install -r requirements.txt
python run_test.py --backend f5tts
```

---

## Pre-Push Hygiene Audit & Judge Evidence Pack

```bash
python phase0/check_repo_hygiene.py --strict
python phase0/build_evidence_pack.py --phase0_dir /content/drive/MyDrive/vaxmedia_outputs --output_dir /content/drive/MyDrive/vaxmedia_outputs/evidence_pack
```

---

## Social Shield v2 — Hybrid Real-Codec BPDA & Creator Video Remuxer (`phase0/social_shield_v2.py`)

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/social_shield_v2.py --input_dir /content/drive/MyDrive/vaxmedia_data --profile all_social --eval_platforms --output_dir /content/drive/MyDrive/vaxmedia_outputs/social_v2")
```

```bash
/content/vax_env/bin/python phase0/social_shield_v2.py --input /content/drive/MyDrive/vaxmedia_data/reel.mp4 --profile instagram --output_dir /content/drive/MyDrive/vaxmedia_outputs/social_v2
```

---

## Social Shield v3 — STFT Harmonic Masking, 4s Chunk-Wise PGD & `afftdn`-BPDA (`phase0/social_shield_v3.py`)

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/social_shield_v3.py --input_dir /content/drive/MyDrive/vaxmedia_data --profile all_social --chunk_sec 4.0 --hop_sec 2.0 --eval_platforms --output_dir /content/drive/MyDrive/vaxmedia_outputs/social_v3")
```

---

## Social Shield Targeted — Distant-Speaker Attraction Push (`phase0/social_shield_targeted.py`)

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/social_shield_targeted.py --input_dir /content/drive/MyDrive/vaxmedia_data --profile all_social --lambda_target 1.0 --eval_platforms --output_dir /content/drive/MyDrive/vaxmedia_outputs/social_targeted")
```

---

## Judge-Ready Audio Demo Kit (`phase0/build_demo_kit.py`)

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && /content/vax_env/bin/python phase0/build_demo_kit.py --phase0_dir /content/drive/MyDrive/vaxmedia_outputs --output_dir /content/drive/MyDrive/vaxmedia_outputs/demo_kit")
```
