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
