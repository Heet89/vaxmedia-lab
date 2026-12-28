# VaxMedia Lab — Compression-Surviving Black-Box Voice Shield (Phase 0 Research & Evidence Repo)

**Status:** `Phase 0 Validated & Locked — Dec 27, 2026` | **Black-Box Isolation:** `Strict (Zero F5-TTS / ECAPA-TDNN Gradients)` | **Equal-SNR Control:** `<= 0.0002 dB` | **Clean-Room App Build:** `Starts Jan 1, 2027`

Zero-shot flow-matching voice cloners (`F5-TTS`) can turn a 5-second WhatsApp voice note or Instagram Reel into a high-similarity (`0.7578–0.8498` `ECAPA-TDNN`) voice clone for emergency family/creator impersonation scams (a rapidly growing threat across Hindi/Hinglish and Indian-English channels), while real social-media codecs (`libopus 16 kbps`, `AAC 96/128 kbps + loudnorm`) strip traditional high-frequency adversarial shields instantly. **VaxMedia** places psychoacoustically gated perturbations directly inside the `300–3,400 Hz` vocal-formant band and optimizes them strictly against a black-box surrogate (`microsoft/wavlm-base-plus-sv` + 3-scale Log-Mel/formant loss) with **Hybrid Real-FFmpeg Codec BPDA** and `-c:v copy` `.mp4` video stream remuxing (evaluated in Phase 0 against held-out `F5TTS_v1_Base` on Indian-accented English speech). Across held-out `F5-TTS` + `ECAPA-TDNN` red-teaming, VaxMedia beats real post-WhatsApp Equal-SNR noise controls across **`3/3` speakers (`mean net_gain_vs_noise = +0.0811`)** after **real mobile WhatsApp forwarding** (`ap: +0.02925`, `jyot: +0.15053`, `raj: +0.06359`) and achieves **`12/12` positive net adversarial gains** across Clean, WhatsApp, Instagram, and YouTube in Distant-Speaker Targeted Decoy mode.

> **Judge & Hackathon Documentation Pack**
> - **8-Slide Pitch Deck & 2-Min Demo Script:** [`docs/PITCH_DECK.md`](docs/PITCH_DECK.md)
> - **8 Toughest Judge Q&A (Empirical Answers):** [`docs/JUDGE_QA.md`](docs/JUDGE_QA.md)
> - **Jan 1, 2027 Fresh-Repo (`vaxmedia-app`) Blueprint:** [`docs/PHASE1_FRESH_REPO_BLUEPRINT.md`](docs/PHASE1_FRESH_REPO_BLUEPRINT.md)
> - **Permanent Engineering & Pin Invariants:** [`AGENTS.md`](AGENTS.md)

---

## System Architecture (Strict Black-Box Air-Gap)

```mermaid
flowchart LR
    A["Clean Voice (.ogg / .wav) or Creator Reel (.mp4 / .mov)"] --> B["Stage A: Black-Box Shield (WavLM-SV + 3-Scale Log-Mel + 300-3400 Hz RMS Gate)"]
    B <--> C["Hybrid Real-FFmpeg BPDA (libopus 16k / AAC 96k-128k + loudnorm + xcorr STE)"]
    B --> D["Protected 24 kHz WAV + Lossless Video Remux (-c:v copy -c:a aac 192k)"]
    B --> E["Equal-SNR Pink Mid-Band Noise Control (<= 0.0002 dB Match)"]
    D --> F["Stage B & C Held-Out Red-Team (F5TTS_v1_Base -> ECAPA-TDNN + STOI / SNR)"]
    E --> F
    F --> G["Gate 3 Real Mobile WhatsApp & Gate 4 Purifiers (afftdn / noisereduce / MetricGAN+)"]
```

---

## Locked Phase 0 Empirical Scorecard (Verified Dec 26–27, 2026)

**Dataset (`N=3` Real Clips):** `ap_real.ogg` (`15.89s`), `jyot_real.ogg` (`4.75s`), `raj_real.ogg` (`10.65s`).
- **Held-Out `ECAPA-TDNN` Verifier Baseline:** Same-speaker split-half mean **`0.6755`** (`ap: 0.8086`, `jyot: 0.6502`, `raj: 0.5678`) vs. different-speaker impostor mean **`0.3201`** (separation gap `0.3555`; `jyot vs raj: 0.3083`).
- **Held-Out `F5TTS_v1_Base` Unprotected Clone Baseline (Indian-Accented English `DEFAULT_BENCHMARK_TEXT`):** `ap: 0.8498`, `jyot: 0.7578`, `raj: 0.7696` in `run_test.py` (`jyot` measured `0.7222` in the independent `social_v2` / `social_targeted` Stage B run due to stochastic flow-matching ODE sampling). *(Note: Hindi/Hinglish voice scams are our target deployment threat context; `IndicF5` was skipped in Phase 0 due to `f5-tts==1.2.0` checkpoint signature incompatibility, so all locked Phase 0 clones evaluate `F5TTS_v1_Base` in English on Indian-accented speakers.)*

| Benchmark / Mode | Channel / Attack | Clone Drop (`sim_orig - sim_shield`) | `net_adv_gain` (vs. Equal-SNR Noise) | Aligned `STOI` / `SNR` | Empirical Verdict & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`social_shield_v2`** (`--eps 0.020`) | `Clean` | `+0.0811` | `+0.0580` | `0.9372` | **Validated Main Baseline** (`jyot` Clean `+0.1981`; mild hiss at `0.020`). |
| **`social_shield_v2`** (`--eps 0.020`) | `WhatsApp_Opus_16k` | `+0.1826` | **`+0.1119`** | `0.9208` | Strongest on short/medium clips (`jyot` WA `+0.3307`). |
| **`social_shield_v2`** (`--eps 0.020`) | `Instagram_AAC_96k` | `+0.1745` | **`+0.1771`** | `0.9092` | Peak social gain (`jyot` IG `+0.4029`); survives `-14 LUFS` `loudnorm`. |
| **`social_shield_v2`** (`--eps 0.020`) | `YouTube_AAC_128k` | `+0.0913` | **`+0.0902`** | `0.9096` | Consistent survival across 48 kHz AAC + `loudnorm`. |
| **`social_shield_targeted`** (`--lambda_target 1.0`) | All 4 Platforms (`3 x 4`) | Up to **`+0.40565`** (`jyot` WA) | **`12 / 12` Positive** (`+0.0023` to `+0.2725`) | `0.8876–0.9441` (`23.27–25.34 dB`) | **Distant-Speaker Decoy Mode:** `jyot` WA `sim_shield = 0.31651` (`< 0.3201` diff-speaker mean); lifts `15.89s` `ap` to `4/4` positive. |
| **`social_shield_v3`** (STFT Harmonic Mask) | `--eps 0.020` & `--eps 0.045` | Insufficient transfer | `11/12` neg (`0.020`); `12/12` neg (`0.045`) | `0.9453–0.9961` (`23.63–26.13 dB`) | **HARD-STOP Ablation:** Zero hiss at `0.020`, but hiding strictly under harmonic peaks preserves `F5-TTS` Mel envelope. |
| **Gate 3 (Real Mobile WhatsApp — 6-File Dec 27 Run)** | Real Phone Forward (`shielded` vs. `noise_ctrl`) | Initial 3-file drop `+0.1542` (`99.5%` ret); Dec 27 ret: `ap 99.5%`, `jyot 52.3%`, `raj` *(verify from `gate3_eval/gate3_results.csv`)* | **`+0.0811` Mean (`3 / 3` Positive)** (`ap +0.02925`, `jyot +0.15053`, `raj +0.06359`) | Shield STOI: `ap 0.8495`, `jyot 0.7870`, `raj 0.8827` (vs. `noise_ctrl`: `0.8803`, `0.8015`, `0.9150`) | **`PASS` vs. Real Post-WA Noise Control (`3/3` positive)**; note stochastic retention variance (`jyot 52.3%` vs. earlier `99.5%`). |
| **Gate 4 (3-Tier Purifier Attack)** | `ffmpeg_afftdn` / `MetricGAN+` / `noisereduce` | Mean survival `67.1%` / `76.4%` (**Worst `jyot`: `5.9%` / `43.2%`**) | Mean `32.9%` / `23.6%` (**Worst `jyot`: `94.1%` / `56.8%`**) | `0.9325` / `0.9052` | **`MODERATE PURIFIER RECOVERY`** on `N=3` mean, **high single-clip vulnerability on `jyot` (`94.1%` `afftdn`)**; `noisereduce` `-243.8%` is unclamped denominator leverage from speech distortion. |
| **Judge Demo Kit (`jyot`, `6/6` READY)** | Unprotected -> Shield v2 -> Real WhatsApp | `0.7222` -> `0.5300` -> **`0.4561`** | Packaged in `demo_kit/` & `showcase.html` | Audition-ready | Offline 6-track HTML5 deck (`build_showcase_html.py`). Note `0.5300`/`0.4561` remain `> 0.3201` diff-speaker mean (`Targeted` WA reached `0.31651`). |

> **HONEST EMPIRICAL LIMITATIONS & THREAT BOUNDARIES**
> 1. **Preliminary Cohort Size (`N=3`) & Language Scope:** Benchmarks cover 3 speakers (`4.75s–15.89s`) evaluated with `F5TTS_v1_Base` on Indian-accented English (`DEFAULT_BENCHMARK_TEXT`); statistical claims carry a `PRELIMINARY (N < 10)` banner until expanded to `N >= 10` multi-accent speakers.
> 2. **Clone-Failure Proof Requires Calibrated EER & Human Listening:** While `Targeted` WhatsApp pushed `jyot` to `0.31651` (below the `0.3201` different-speaker mean), `v2` Clean (`0.5300`) and post-WhatsApp (`0.4561`) remain above `0.3201`. Unbiased Gate 1 EER calibration (`_ref` + `_real` separate utterances), **Clone Rejection Rate (%)**, and blind human listening checks are required next to conclusively quantify clone failure.
> 3. **Long-Clip Dilution (`ap`, `15.89s`):** Utterance-level `WavLM` pooling weakens untargeted `v2` gradients on 15s+ clips; `social_shield_targeted.py` achieved `4/4` positive platforms on `ap` (`Clean +0.0057`, `WA +0.0035`, `IG +0.040`, `YT +0.0635`), though margins remain small.
> 4. **Purifier Worst-Case (`jyot` `94.1%`) & Diffusion Boundary:** Single-speaker `jyot` experienced **`94.1%` (`ffmpeg_afftdn`)** and **`56.8%` (`metricgan_plus`)** similarity recovery (partially masked in the `32.9%` / `23.6%` `N=3` raw mean), while `noisereduce` (`-243.8%`) reflects denominator leverage from speech distortion rather than true survival. Generative diffusion purifiers (`De-AntiFake`, `VocalBridge`) and historical public uploads remain outside passive shield scope (pair with Family Safe-Word).
> 5. **Gate 3 Stochastic Retention Variance & `.mp4` Cascaded AAC Status:** In the Dec 27 6-file real-phone WhatsApp evaluation (`gate3_eval/`), all `3/3` speakers beat real post-WhatsApp Equal-SNR noise controls (`mean net_gain_vs_noise = +0.0811`: `ap +0.02925`, `jyot +0.15053`, `raj +0.06359`), while `jyot` retention varied to `52.3%` (vs. `ap 99.5%` and `99.5%` in the earlier 3-file run; verify `raj` & overall 6-file retention directly from `gate3_eval/gate3_results.csv`). Creator `.mp4` remuxing (`-c:v copy -c:a aac -b:a 192k`) remains simulated/`--dry_run` verified until real YouTube/Instagram upload-download testing (`phase0/eval_social_upload.py`).

---

## Reproducible Phase 0 Runners (Google Colab T4 & Local CLI)

### 1. Judge Audio Demo Kit & Offline HTML5 Showcase (`phase0/build_demo_kit.py` + `phase0/build_showcase_html.py`)
Packages the 6 numbered listening tracks (`01_original.wav`..`06_shielded_v3_clean_ablation.wav`) and compiles a 100% offline dark-mode HTML5 Judge Showcase (`--embed_media` encodes WAVs and PNG charts into a single portable `.html` file):

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && /content/vax_env/bin/python phase0/build_demo_kit.py --phase0_dir /content/drive/MyDrive/vaxmedia_outputs --output_dir /content/drive/MyDrive/vaxmedia_outputs/demo_kit && /content/vax_env/bin/python phase0/build_showcase_html.py --demo_kit_dir /content/drive/MyDrive/vaxmedia_outputs/demo_kit --report_dir /content/drive/MyDrive/vaxmedia_outputs/report --output_html /content/drive/MyDrive/vaxmedia_outputs/demo_kit/showcase.html --embed_media")
```

### 2. Social Shield v2 — Validated Main Baseline & Lossless `.mp4` Remuxer (`phase0/social_shield_v2.py`)

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/social_shield_v2.py --input_dir /content/drive/MyDrive/vaxmedia_data --profile all_social --eval_platforms --output_dir /content/drive/MyDrive/vaxmedia_outputs/social_v2")
```

```bash
/content/vax_env/bin/python phase0/social_shield_v2.py --input /content/drive/MyDrive/vaxmedia_data/reel.mp4 --profile instagram --output_dir /content/drive/MyDrive/vaxmedia_outputs/social_v2
```

### 3. Social Shield Targeted — Distant-Speaker Decoy Mode (`phase0/social_shield_targeted.py`)

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/social_shield_targeted.py --input_dir /content/drive/MyDrive/vaxmedia_data --profile all_social --lambda_target 1.0 --eval_platforms --output_dir /content/drive/MyDrive/vaxmedia_outputs/social_targeted")
```

### 4. Social Shield v3 — STFT Harmonic Masking Hard-Stop Ablation (`phase0/social_shield_v3.py`)

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/social_shield_v3.py --input_dir /content/drive/MyDrive/vaxmedia_data --profile all_social --chunk_sec 4.0 --hop_sec 2.0 --eval_platforms --output_dir /content/drive/MyDrive/vaxmedia_outputs/social_v3")
```

---

## Phase 0 Red-Team Gates (Gates 1 – 4)

### Gate 1 — ECAPA-TDNN EER Calibration & Baseline Runners (`phase0/gate1_calibrate.py`, `phase0/test_indic.py`, `run_test.py`)

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/gate1_calibrate.py --input_dir /content/drive/MyDrive/vaxmedia_data --allow_single_clip_split --output_dir /content/drive/MyDrive/vaxmedia_outputs/gate1")
```

```bash
pip install -r requirements.txt
python run_test.py --backend f5tts
/content/vax_env/bin/python phase0/test_indic.py --input_dir /content/drive/MyDrive/vaxmedia_data --output_dir ./outputs
```

### Gate 2 — Direct Black-Box Voice Shield Benchmark (`phase0/gate2_shield_benchmark.py`)

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/gate2_shield_benchmark.py --input_dir /content/drive/MyDrive/vaxmedia_data --output_dir /content/drive/MyDrive/vaxmedia_outputs/gate2")
```

### Gate 3 — Real WhatsApp & Opus Compression Evaluation (`phase0/prepare_wa_manifest.py` + `phase0/gate3_whatsapp_eval.py`)

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("cd /content/vaxmedia-lab && /content/vax_env/bin/python phase0/prepare_wa_manifest.py --wa_dir /content/drive/MyDrive/vaxmedia_whatsapp --speakers ap_real,jyot_real,raj_real --output_manifest /content/drive/MyDrive/vaxmedia_whatsapp/manifest_template.json")
```

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/gate3_whatsapp_eval.py --orig_dir /content/drive/MyDrive/vaxmedia_data --gate2_dir /content/drive/MyDrive/vaxmedia_outputs/gate2 --simulate_opus --output_dir /content/drive/MyDrive/vaxmedia_outputs/gate3_sim")
```

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/gate3_whatsapp_eval.py --orig_dir /content/drive/MyDrive/vaxmedia_data --gate2_dir /content/drive/MyDrive/vaxmedia_outputs/gate2 --wa_dir /content/drive/MyDrive/vaxmedia_whatsapp --output_dir /content/drive/MyDrive/vaxmedia_outputs/gate3_eval")
```

### Gate 4 — 3-Tier Adaptive Purifier / Denoiser Survival (`phase0/gate4_denoiser_eval.py`)

```python
from google.colab import drive; drive.mount("/content/drive"); get_ipython().system("(git -C /content/vaxmedia-lab pull || git clone https://github.com/Heet89/vaxmedia-lab.git /content/vaxmedia-lab) && cd /content/vaxmedia-lab && bash phase0/colab_setup.sh && /content/vax_env/bin/python phase0/gate4_denoiser_eval.py --orig_dir /content/drive/MyDrive/vaxmedia_data --shielded_dir /content/drive/MyDrive/vaxmedia_outputs/gate2/gate2_whatsapp_ready --gate_baseline_csv /content/drive/MyDrive/vaxmedia_outputs/gate2/gate2_results.csv --include_noise_ctrl --output_dir /content/drive/MyDrive/vaxmedia_outputs/gate4")
```

---

## Automated Reporting, Evidence Pack & Strict Repo Hygiene (`phase0/generate_report.py`, `phase0/build_evidence_pack.py`, `phase0/check_repo_hygiene.py`)

```bash
/content/vax_env/bin/python phase0/generate_report.py --phase0_dir /content/drive/MyDrive/vaxmedia_outputs --output_dir /content/drive/MyDrive/vaxmedia_outputs/report
/content/vax_env/bin/python phase0/build_evidence_pack.py --phase0_dir /content/drive/MyDrive/vaxmedia_outputs --output_dir /content/drive/MyDrive/vaxmedia_outputs/evidence_pack
python phase0/check_repo_hygiene.py --strict
```

---

## Clone Rejection Rate, Blind Human Listening Pack & Real Social Upload Proof (`phase0/score_rejection_rate.py`, `phase0/build_blind_test_pack.py`, `phase0/eval_social_upload.py`)

```bash
/content/vax_env/bin/python phase0/score_rejection_rate.py --phase0_dir /content/drive/MyDrive/vaxmedia_outputs --output_dir /content/drive/MyDrive/vaxmedia_outputs/rejection_audit
/content/vax_env/bin/python phase0/build_blind_test_pack.py --demo_kit_dir /content/drive/MyDrive/vaxmedia_outputs/demo_kit --output_dir /content/drive/MyDrive/vaxmedia_outputs/demo_kit/blind_test --seed 42
/content/vax_env/bin/python phase0/eval_social_upload.py --orig_media /content/drive/MyDrive/vaxmedia_data/reel_orig.mp4 --protected_media /content/drive/MyDrive/vaxmedia_outputs/social_v2/reel_orig_protected.mp4 --downloaded_media /content/drive/MyDrive/vaxmedia_uploads/reel_youtube_dl.mp4 --downloaded_orig_media /content/drive/MyDrive/vaxmedia_uploads/reel_orig_youtube_dl.mp4 --platform youtube --output_dir /content/drive/MyDrive/vaxmedia_outputs/social_upload
```

---

## Controlled 1-Change A/B Ablation, `N=10+` Public Speaker Expansion & 2nd Held-Out Cloner `XTTS-v2` (`phase0/social_shield_ablation.py`, `phase0/prep_public_speakers.py`, `phase0/colab_setup_cloner2.sh`, `phase0/eval_cloner2_xtts.py`)

```bash
/content/vax_env/bin/python phase0/social_shield_ablation.py --input_dir /content/drive/MyDrive/vaxmedia_data --mode targeted --fix_loudnorm_rms --eval_afftdn --output_dir /content/drive/MyDrive/vaxmedia_outputs/ablation_loudnorm_rms
/content/vax_env/bin/python phase0/prep_public_speakers.py --output_dir /content/drive/MyDrive/vaxmedia_data_n10 --num_speakers 10 --min_sec 5.5 --max_sec 10.5 --merge_from_dir /content/drive/MyDrive/vaxmedia_data
bash phase0/colab_setup_cloner2.sh && /content/cloner2_env/bin/python phase0/eval_cloner2_xtts.py --stage clone --orig_dir /content/drive/MyDrive/vaxmedia_data --shield_dir /content/drive/MyDrive/vaxmedia_outputs/social_v2 --output_dir /content/drive/MyDrive/vaxmedia_outputs/cloner2_xtts && /content/vax_env/bin/python phase0/eval_cloner2_xtts.py --stage verify --output_dir /content/drive/MyDrive/vaxmedia_outputs/cloner2_xtts
```

---

## Fair High-Fidelity F5-TTS Demo + Leak-Free Blind Pack & Master Zero-GPU Verifier (`phase0/build_clean_demo_blind.py`, `phase0/audit_phase0_final.py`)

```bash
/content/vax_env/bin/python phase0/build_clean_demo_blind.py --orig_wav /content/drive/MyDrive/vaxmedia_data_n10/pub01_real.wav --shielded_wav /content/drive/MyDrive/vaxmedia_outputs/social_targeted/pub01_real_shielded.wav --ref_text "Exact manual transcript spoken in the reference recording." --nfe_step 64 --pad_silence_sec 1.0 --max_ref_sec 10.0 --output_dir /content/drive/MyDrive/vaxmedia_outputs/clean_demo_blind
/content/vax_env/bin/python phase0/audit_phase0_final.py --phase0_dir /content/drive/MyDrive/vaxmedia_outputs --output_dir /content/drive/MyDrive/vaxmedia_outputs/final_audit
```
