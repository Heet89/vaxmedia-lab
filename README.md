# VaxMedia Lab — Compression-Surviving Black-Box Voice Shield (Phase 0 Research & Evidence Repo)

**Status:** `Phase 0 Frozen & Locked — Dec 29, 2026 (StaleWarnings=0)` | **Black-Box Isolation:** `Strict (Zero F5-TTS / ECAPA-TDNN Gradients)` | **Equal-SNR Control:** `<= 0.0002 dB` | **Clean-Room App Build:** `Starts Jan 1, 2027`

Zero-shot flow-matching voice cloners (`F5-TTS`) can turn a 5-second WhatsApp voice note or Instagram Reel into a high-similarity (`0.7578–0.8498` `ECAPA-TDNN`) voice clone for emergency family/creator impersonation scams (a rapidly growing threat across Hindi/Hinglish and Indian-English channels), while real social-media codecs (`libopus 16 kbps`, `AAC 96/128 kbps + loudnorm`) strip traditional high-frequency adversarial shields instantly. **VaxMedia** places psychoacoustically gated perturbations directly inside the `300–3,400 Hz` vocal-formant band and optimizes them strictly against a black-box surrogate (`microsoft/wavlm-base-plus-sv` + 3-scale Log-Mel/formant loss) with **Hybrid Real-FFmpeg Codec BPDA** and `-c:v copy` `.mp4` video stream remuxing (evaluated in Phase 0 against held-out `F5TTS_v1_Base` on Indian-accented English speech). Across held-out `F5-TTS` + `ECAPA-TDNN` red-teaming, VaxMedia achieves **`0.00%` EER (`ROC-AUC = 1.0000`)** on both Public (`N=10`, threshold `0.5315`) and In-Domain Indian (`gate1_indian_n3`, `N=3`: `heet`, `paras`, `yogendar`, threshold `0.5774`) calibrations, beats real post-WhatsApp Equal-SNR noise controls across **`3/3` Indian speakers (`6 rows`, `mean post_wa_drop = 0.10623`, `mean net_gain = +0.08112`, `75.9%` mean retention)**, achieves **`100.0%` hard clone rejection (`@ 0.5774`)** on Real YouTube Unlisted (`N=1`, **STOI `0.6944 -> 0.6940`**), and lifts cross-platform performance with our winning **`random_subwindows` (`targeted_subwin2x4p0s`)** ablation (`Clean 0.0923`, `IG 0.1218`, `WA 0.1438`, `YT 0.0732`; `25.0%` hard reject `@ 0.5774`).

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

## Locked Phase 0 Empirical Closeout Scorecard (Verified Dec 28–29, 2026 | `StaleWarnings=0`)

**Datasets & Calibrated Held-Out `ECAPA-TDNN` Baselines:**
- **Gate 1 Public Calibration (`N=10` Speakers, Separate Utterances):** Calibrated EER Threshold = **`0.5315`** | **EER = `0.00%`** | **ROC-AUC = `1.0000`** | Mean Genuine Similarity = **`0.8016`** vs. Mean Impostor Similarity = **`0.1305`**.
- **Gate 1 In-Domain Indian Voice Calibration (`gate1_indian_n3/gate1_threshold.json`, `N=3`: `heet`, `paras`, `yogendar`):** Calibrated EER Threshold = **`0.5774`** | **EER / FAR / FRR = `0.00%`** | **ROC-AUC = `1.0000`** | Mean Genuine Similarity = **`0.8025`** vs. Mean Impostor Similarity = **`0.2054`** (separation gap **`+0.5971`**). *(Initial single-clip split-half reference in `run_test.py` measured `0.6755` genuine vs. `0.3201` impostor on `ap_real.ogg` `15.89s`, `jyot_real.ogg` `4.75s`, `raj_real.ogg` `10.65s`.)*
- **Held-Out `F5TTS_v1_Base` Unprotected Clone Baseline (Indian-Accented English `DEFAULT_BENCHMARK_TEXT`):** `ap: 0.8498`, `jyot: 0.7578`, `raj: 0.7696` in `run_test.py` (`jyot` measured `0.7222` in the independent `social_v2` / `social_targeted` Stage B run due to stochastic flow-matching ODE sampling). *(Hindi/Hinglish voice scams are our target deployment threat context; `IndicF5` was skipped in Phase 0 due to `f5-tts==1.2.0` checkpoint signature incompatibility, so all locked Phase 0 clones evaluate `F5TTS_v1_Base` in English on Indian-accented speakers.)*
- **Hard Clone Rejection Rates (`@ 0.5774` In-Domain Indian EER vs. `@ 0.5315` Public EER | `StaleWarnings=0`):**
  - `social_v2` (`--eps 0.020`): **`33.3%`** (`@ 0.5315`: **`25.0%`**) | `social_targeted`: **`8.3%`** (`@ 0.5315`: **`8.3%`**) | `gate3_whatsapp`: **`0.0%`** (`@ 0.5315`: **`0.0%`**) | `social_yt_eval` (Real YouTube Unlisted, `N=1`): **`100.0%`** (`@ 0.5774`).
  - Controlled 1-Change Ablations (`@ 0.5774`): `afftdnBPDA` **`25.0%`** | `subwin2x4p0s` **`25.0%`** | `loudnormRMS` **`16.7%`**.

| Benchmark / Gate | Channel / Configuration | Measured Similarity / Drop / Hard Rejection | `net_adv_gain` / Retention | Aligned `STOI` / Latency | Locked Closeout Verdict & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Gate 1 — Public (`N=10`)** | Separate-Utterance `ECAPA-TDNN` | **Thr = `0.5315`** (`EER = 0.00%`, `AUC = 1.0000`) | Genuine `0.8016` vs. Impostor `0.1305` | — | **Locked Public Verifier Baseline** (`+0.6711` separation). |
| **Gate 1 — Indian (`gate1_indian_n3`, `N=3`)** | In-Domain Indian (`heet`, `paras`, `yogendar`) | **Thr = `0.5774`** (`EER/FAR/FRR = 0.00%`, `AUC = 1.0000`) | Genuine `0.8025` vs. Impostor `0.2054` (`+0.5971` gap) | — | **Locked In-Domain Indian Threshold** (`gate1_indian_n3/gate1_threshold.json`). |
| **`social_shield_v2`** (`--eps 0.020`) | `Clean` / `WA` / `IG` / `YT` | Drops: `+0.0811` / `+0.1826` / `+0.1745` / `+0.0913` (**`33.3%` Reject `@ 0.5774`**; `25.0%` `@ 0.5315`) | `+0.0580` / **`+0.1119`** / **`+0.1771`** / **`+0.0902`** | STOI `0.9092–0.9372` | **Validated Main Baseline** (`jyot` IG `+0.4029`, WA `+0.3307`; mild hiss at `0.020`). |
| **`social_shield_targeted`** (`--lambda_target 1.0`) | All 4 Platforms (`3 x 4`) | Up to **`+0.40565`** drop (`jyot` WA `0.31651`; **`8.3%` Reject `@ 0.5774` & `@ 0.5315`**) | **`12 / 12` Positive** (`+0.0023` to `+0.2725`) | STOI `0.8876–0.9441` (`23.27–25.34 dB`) | **Distant-Speaker Decoy Mode:** Every speaker-platform pair positive over Equal-SNR noise. |
| **Ablation Winner (`targeted_subwin2x4p0s`)** | `random_subwindows` (`2 x 4.0s`) | **`25.0%` Reject `@ 0.5774`** (`afftdnBPDA 25.0%`, `loudnormRMS 16.7%`) | **`Clean 0.0923` \| `IG 0.1218` \| `WA 0.1438` \| `YT 0.0732`** | **`25.75s / clip`** Stage A wall time | **Winning 1-Change Ablation:** Counters full-utterance `WavLM` pooling dilution without Hann OLA artifacts. |
| **`social_shield_v3`** (STFT Harmonic Mask) | `--eps 0.020` & `--eps 0.045` | Insufficient black-box transfer | `11/12` neg (`0.020`); `12/12` neg (`0.045`) | STOI `0.9453–0.9961` (`23.63–26.13 dB`) | **HARD-STOP Ablation:** Zero hiss at `0.020`, but hiding strictly under harmonic peaks preserves `F5-TTS` Mel envelope. |
| **Gate 3 (Real Mobile WhatsApp — `6 rows`)** | `REAL_WHATSAPP` (`ap`, `jyot`, `raj`: `shielded` + `noise_ctrl`) | **Mean `post_wa_drop = 0.10623`** (`0.0%` Hard Reject `@ 0.5774` & `@ 0.5315`) | **`+0.08112` Mean (`3 / 3` Positive)**; **`75.9%` Mean Retention** (`ap: 99.5%`, `jyot: 52.3%`, `raj: N/A` — `2/3` valid) | **Mean STOI `0.8397` (shield) vs. `0.8656` (`noise_ctrl`)** (`ap 0.8495/0.8803`, `jyot 0.7870/0.8015`, `raj 0.8827/0.9150`) | **`PASS` on Differential Real WhatsApp Survival (`6 rows`)**; `ap +0.02925`, `jyot +0.15053`, `raj +0.06359`. |
| **Real YouTube Unlisted (`social_yt_eval`, `N=1`)** | Platform Upload-Download Round-Trip | **`100.0%` Hard Reject `@ 0.5774`** | Verified via `eval_social_upload.py` | **YouTube STOI: `0.6944 -> 0.6940`** (`-0.0004`) | **Real-Platform Upload Proof:** Full clone rejection `@ 0.5774` with negligible intelligibility delta. |
| **Gate 4 (3-Tier Purifier Attack)** | `ffmpeg_afftdn` / `MetricGAN+` / `noisereduce` | Mean survival `67.1%` / `76.4%` (**Worst `jyot`: `5.9%` / `43.2%`**) | Mean recovery `32.9%` / `23.6%` (**Worst `jyot`: `94.1%` / `56.8%`**) | STOI `0.9325` / `0.9052` | **`MODERATE PURIFIER RECOVERY`** on `N=3` mean; **high single-clip vulnerability on `jyot` (`94.1%` `afftdn`)**; `noisereduce` `-243.8%` is unclamped denominator leverage. |
| **Realistic Fair Blind Demo (`clean_demo_blind/`)** | `build_clean_demo_blind.py` (`nfe_step=64`, `cfg=2.0`) | Outputs: `reference_original.wav`, `sample_A.wav`, `sample_B.wav`, `01_original.wav` | Ear check: `sample_A` noticeably less similar; `sample_B` retains slight similarity | **5-Friend Blind Poll:** **`TBD (same-speaker pack regeneration & 5-friend poll in progress)`** | Fair `1.0s`-padded parity clones + Offline 6-track `showcase.html` (`jyot`: `0.7222 -> 0.5300 -> 0.4561`). |

> **HONEST EMPIRICAL LIMITATIONS & THREAT BOUNDARIES**
> 1. **Indian Cohort Size (`N=3`) vs. Public Calibration (`N=10`):** Gate 1 verifier calibration is locked on both `N=10` public speakers (`0.5315` EER, `0.00%` EER) and `N=3` in-domain Indian speakers (`gate1_indian_n3`: `heet`, `paras`, `yogendar` -> `0.5774` EER, `0.00%` EER), while end-to-end Indian shield red-teaming covers `N=3` speakers (`ap`, `jyot`, `raj`) evaluated with `F5TTS_v1_Base` in Indian-accented English.
> 2. **Hard EER Rejection Rate vs. Differential Drop (`@ 0.5774` & `@ 0.5315`):** At the in-domain Indian EER threshold (`0.5774`), hard clone rejection rates are **`33.3%`** on `social_v2` (`25.0%` `@ 0.5315`), **`8.3%`** on `social_targeted` (`8.3%` `@ 0.5315`), **`100.0%`** on Real YouTube Unlisted (`social_yt_eval`, `N=1`), **`25.0%`** on `afftdnBPDA` & `subwin2x4p0s` (`16.7%` on `loudnormRMS`), and **`0.0%`** on `gate3_whatsapp` (`@ 0.5774` & `@ 0.5315`, despite **`0.10623`** mean `post_wa_drop`, **`75.9%`** mean retention across valid denominators `ap: 99.5%`, `jyot: 52.3%`, `raj: N/A`, and **`+0.08112`** mean `net_gain` over Equal-SNR noise across `3/3` speakers). Hence we report **both** binary rejection and differential drop, paired with our blind listening check (**5-friend poll: `TBD (same-speaker pack regeneration & 5-friend poll in progress)`**).
> 3. **Long-Clip Dilution & Winning Sub-Window Fix:** Full-utterance `WavLM` pooling diluted `v2` gradients on `15.89s` `ap`; our controlled 1-change ablation winner **`random_subwindows` (`targeted_subwin2x4p0s`, `25.75s/clip`, `25.0%` reject `@ 0.5774`)** lifted cross-platform gains to **`Clean 0.0923`**, **`Instagram 0.1218`**, **`WhatsApp 0.1438`**, and **`YouTube 0.0732`**.
> 4. **Purifier Worst-Case (`jyot` `94.1%`) & Diffusion Boundary:** Single-speaker `jyot` experienced **`94.1%` (`ffmpeg_afftdn`)** and **`56.8%` (`metricgan_plus`)** similarity recovery (partially averaged down in the `32.9%` / `23.6%` `N=3` mean). Generative diffusion purifiers (`De-AntiFake`, `VocalBridge`) and historical public uploads remain outside passive shield scope (addressed via Exposure Audit + Family Safe-Word).

---

## Phase 0 Freeze & Phase 1 Readiness (`vaxmedia-app` Starts 1 Jan 2027)

Phase 0 empirical research and verification scripts in `vaxmedia-lab` are **frozen** (`StaleWarnings=0` in `PHASE0_VERIFIED_NUMBERS.md`). Zero web UI, FastAPI, or Docker application code resides in this repository; clean-room product development for **`vaxmedia-app`** begins on **1 Jan 2027** with infrastructure accounts pre-verified:
- **Docker Hub (`heet89`):** Verified active (container registry ready for GPU worker images).
- **Vercel (`heet89`, Hobby plan):** Verified active (frontend deployment target ready).
- **Nosana (`fundforaistartup@gmail.com`):** Account logged in, `$0.00` current balance (pending `$70` hackathon GPU grant).
- **Nebius (`$25 + $25` credits):** Startup/grant application in review (confirmation email received 28 Dec 2026).
- **Hugging Face Access:** Read-only runtime secret rotated and verified in Colab (zero credentials or private blind-test keys committed to Git).
- **Pending Human Tally Only:** 5-friend blind listening poll status is **`TBD (same-speaker pack regeneration & 5-friend poll in progress)`**.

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
