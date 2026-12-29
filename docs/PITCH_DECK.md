# VaxMedia — 8-Slide Hackathon Pitch Deck & 2-Minute Demo Script

*Empirical Base: Phase 0 Frozen Closeout (`vaxmedia-lab` & `PHASE0_VERIFIED_NUMBERS.md`, Dec 28–29, 2026 | `StaleWarnings=0`) | Clean-Room Production Build: Starts Jan 1, 2027 (`vaxmedia-app`)*

---

## Part 1: 8-Slide Pitch Deck Outline

### Slide 1 — The 5-Second Voice Scam Crisis & Verified Threat Baseline
- **Problem:** Zero-shot flow-matching voice cloners (`F5-TTS`) turn a single **4.75–15.89 second** WhatsApp voice note or Instagram/YouTube clip into a high-similarity voice clone for family/creator impersonation scams (targeting Hindi/Hinglish and Indian-English speakers).
- **Calibrated Held-Out `ECAPA-TDNN` Verifier (`0.00%` EER on Both Public & In-Domain Indian Voices):**
  - **Public Calibration (`N=10` speakers):** EER Threshold **`0.5315`** (`EER = 0.00%`, `ROC-AUC = 1.0000`; Mean Genuine **`0.8016`** vs. Mean Impostor **`0.1305`**).
  - **In-Domain Indian Voice Calibration (`gate1_indian_n3/gate1_threshold.json`, `N=3`: `heet`, `paras`, `yogendar`):** EER Threshold **`0.5774`** (`EER / FAR / FRR = 0.00%`, `ROC-AUC = 1.0000`; Mean Genuine **`0.8025`** vs. Mean Impostor **`0.2054`**, separation gap **`+0.5971`**).
- **Measured Unprotected Attack (`F5TTS_v1_Base`, Indian-Accented English):** Unprotected clones reach **`0.7578–0.8498`** `ECAPA-TDNN` similarity (`ap: 0.8498`, `jyot: 0.7578` / `0.7222` across independent ODE runs, `raj: 0.7696`) — well above both the `0.5315` public and `0.5774` Indian verification thresholds.

---

### Slide 2 — Why Existing Voice Defenses Die on Social Media
- **Failure Mode 1 — High-Frequency Adversarial Hiss (>4 kHz):** Standard adversarial audio perturbations concentrate above 4 kHz and are stripped instantly by **WhatsApp Opus 16 kbps VoIP** low-pass framing or basic spectral gating.
- **Failure Mode 2 — Passive Audio Watermarks:** Flow-matching cloners (`F5-TTS`) do **not** splice reference waveforms; they synthesize brand-new waveforms from Mel conditioning, destroying reference-clip watermarks unless scammer-run open-weight models cooperate (they do not).
- **Failure Mode 3 — White-Box Lab Benchmarks:** Many academic defenses optimize directly against the same speaker encoder used for evaluation, inflating lab scores that collapse on unseen cloners and real telecom channels.

---

### Slide 3 — VaxMedia Black-Box + Hybrid Real-Codec BPDA Architecture
- **Strict Zero-Cheating Black-Box Separation:**
  - **Surrogate Only (Stage A):** `microsoft/wavlm-base-plus-sv` speaker repulsion / distant-speaker decoy attraction + **3-scale differentiable Log-Mel & formant disruption** (STFT windows `256 / 512 / 1024` in `250–3,600 Hz`).
  - **Strictly Held-Out Red-Team (Stages B & C):** `F5TTS_v1_Base` cloner and `speechbrain/spkrec-ecapa-voxceleb` verifier **never** appear in PGD gradients or loss functions.
- **Psychoacoustic Mid-Band Placement:** Perturbations are projected into a **`300–3,400 Hz` raised-cosine vocal-formant bandpass** gated by short-time RMS speech activity (zero hiss in silent pauses; `>8 kHz` air preserved at 24 kHz export).
- **Hybrid Real-FFmpeg BPDA + Winning Sub-Window Sampling:** Every `--bpda_every` steps runs a **real FFmpeg codec round-trip** (`libopus 16k VoIP`, `aac 96k + loudnorm`, `aac 128k + loudnorm`) phase-aligned via FFT cross-correlation (`align_signals_xcorr`) with Straight-Through Estimator gradients, upgraded with **`random_subwindows` (`targeted_subwin2x4p0s`)** to prevent long-clip gradient dilution.
- **Equal-SNR Scientific Control:** Every shielded clip is benchmarked against a speech-shaped pink mid-band random noise control matched within **`<= 0.0002 dB`** on disk.

---

### Slide 4 — Multi-Platform, Ablations & Hard Clone Rejection (`@ 0.5774` vs. `@ 0.5315`)
- **Mode A — `social_shield_v2` (`--eps 0.020`, Validated Baseline | `33.3%` Hard Reject `@ 0.5774`; `25.0%` `@ 0.5315`):**
  - **Clean Direct:** Clone drop **`+0.0811`**, `net_adv_gain` **`+0.0580`**, STOI **`0.9372`**.
  - **WhatsApp Opus 16k:** Clone drop **`+0.1826`**, `net_adv_gain` **`+0.1119`**, STOI **`0.9208`**.
  - **Instagram AAC 96k + Loudnorm:** Clone drop **`+0.1745`**, `net_adv_gain` **`+0.1771`**, STOI **`0.9092`**.
  - **YouTube AAC 128k + Loudnorm:** Clone drop **`+0.0913`**, `net_adv_gain` **`+0.0902`**, STOI **`0.9096`**.
- **Mode B — `social_shield_targeted` (`--lambda_target 1.0` | `8.3%` Hard Reject `@ 0.5774` & `@ 0.5315`):**
  - Achieved **`12/12` positive `net_adv_gain` rows** across all 3 speakers and 4 platforms (`STOI 0.8876–0.9441`, Clean SNR `23.27–25.34 dB`), pushing `jyot` WhatsApp clone similarity to **`0.31651`** (`drop = +0.40565`, `net_adv_gain = +0.2725`).
- **Winning 1-Change Ablation — `random_subwindows` (`targeted_subwin2x4p0s`, `25.75s/clip`):**
  - Cross-platform scores: **Clean `0.0923`** | **Instagram `0.1218`** | **WhatsApp `0.1438`** | **YouTube `0.0732`**.
  - Hard clone rejection across ablations (`@ 0.5774` Indian EER): **`afftdnBPDA 25.0%`** | **`subwin2x4p0s 25.0%`** | **`loudnormRMS 16.7%`**.
- **Real YouTube Unlisted Upload (`social_yt_eval`, `N=1`):** Achieved **`100.0%` hard clone rejection (`@ 0.5774`)** with **YouTube STOI `0.6944 -> 0.6940`** (`-0.0004` delta — negligible speech intelligibility impact).

---

### Slide 5 — Real Mobile WhatsApp (Gate 3) & Adaptive Denoiser Red-Team (Gate 4)
- **Gate 3 — Real Mobile WhatsApp Voice-Note Forward (`6 rows`, `REAL_WHATSAPP`, Indian speakers `ap`, `jyot`, `raj`):**
  - **Differential Survival (`PASS`):** Mean `post_wa_drop` = **`0.10623`** | Mean `net_gain` vs. equal-SNR `noise_ctrl` = **`+0.08112` (`3/3` speakers positive: `ap +0.02925`, `jyot +0.15053`, `raj +0.06359`)**.
  - **Retention & Aligned STOI:** Mean retention = **`75.9%`** across valid retention rows (`ap: 99.5%`, `jyot: 52.3%`, `raj: N/A` — 3 speakers tested, 2 valid retention denominators) | Mean Aligned STOI = **`0.8397` (shield)** vs. **`0.8656` (`noise_ctrl`)** (`ap 0.8495/0.8803`, `jyot 0.7870/0.8015`, `raj 0.8827/0.9150`).
  - **Hard EER Threshold Transparency:** Hard clone rejection on `gate3_whatsapp` is **`0.0%`** (`@ 0.5774` & `@ 0.5315`), reported transparently alongside the `0.10623` mean drop and `+0.08112` noise-controlled gain (`StaleWarnings=0`).
- **Gate 4 — 3-Tier Adaptive Purifier Attack (`MODERATE` on `N=3` mean, `HIGH` single-clip variance on `jyot`):**
  - `ffmpeg_afftdn` (telecom FFT denoiser): **`32.9%` `N=3` raw mean recovery (`67.1%` survival, STOI `0.9325`)**, **but worst-case clip `jyot` reached `94.1%` recovery (`5.9%` survival)**.
  - `speechbrain/metricgan-plus-voicebank` (neural enhancer): **`23.6%` `N=3` raw mean recovery (`76.4%` survival, STOI `0.9052`)**; **worst-case `jyot` reached `56.8%` recovery (`43.2%` survival)**.
  - `noisereduce`: **`-243.8%` unclamped mean ratio** — small-denominator leverage from speech distortion, reported clamped to `[0%, 100%]` in scorecards.

---

### Slide 6 — Scientific Honesty: Why We Hard-Stopped `v3` STFT Harmonic Masking
- **Hypothesis Tested (`social_shield_v3`):** Constrain perturbations strictly under clean STFT harmonic peaks + 4.0s overlapping Hann chunks to eliminate the mild `--eps 0.020` background hiss of `v2`.
- **Measured Outcome (HARD-STOP Ablation):**
  - At `--eps 0.020`: Ear-check achieved zero audible hiss (`STOI 0.9453–0.9961`, `SNR 23.63–26.13 dB`), **but `11/12` rows yielded negative `net_adv_gain`**.
  - At `--eps 0.045 --lr 0.005`: Audible artifacts appeared on `ap` (`SNR 17.77–19.67 dB`), yet **`12/12` rows remained negative `net_adv_gain`** (`-0.0228` to `-0.1972`).
- **Key Physics Finding:** Hiding perturbations strictly beneath a speaker's existing harmonic peaks leaves the macro vocal-tract spectral envelope intact for `F5-TTS` Mel conditioning. Disrupting zero-shot flow-matching cloners **requires** inter-harmonic formant energy (`v2` / `Targeted` / `targeted_subwin2x4p0s`).

---

### Slide 7 — Realistic Fair Blind Listening Demo & Offline Judge Deck
- **Realistic Fair Blind Listening Pack (`clean_demo_blind/` via `build_clean_demo_blind.py`):**
  - Generated with strict parity (`nfe_step=64`, `cfg=2.0`, `1.0s` trailing silence pad, `<= 10.0s` pre-pad guard) -> shareable `reference_original.wav`, `sample_A.wav`, `sample_B.wav`, and `01_original.wav` (experimenter key isolated outside shareable pack).
  - **Initial Perceptual Ear Check:** `sample_A` sounds noticeably less similar while `sample_B` retains slight similarity to the original speaker, demonstrating clear perceptual separation.
  - **5-Friend Blind Listening Poll:** **`TBD (same-speaker pack regeneration & 5-friend poll in progress)`**.
- **100% Offline Judge Showcase (`showcase.html` on `jyot`, `6/6` tracks `READY` + `-c:v copy` `.mp4` Remuxer):**
  - Auditions unprotected (`0.7222`) -> pre-upload Shield v2 (`0.5300`) -> post-real-WhatsApp (`0.4561`), alongside creator `-c:v copy -c:a aac -b:a 192k` video remuxing (Real YouTube Unlisted `100.0%` reject `@ 0.5774`, STOI `0.6944 -> 0.6940`).

---

### Slide 8 — Phase 0 Freeze, Honest Boundaries & Jan 1 Readiness (`vaxmedia-app`)
- **Transparent Phase 0 Boundaries (`PHASE0_VERIFIED_NUMBERS.md`, `StaleWarnings=0`):**
  - Indian end-to-end shield cohort is `N=3` (`ap`, `jyot`, `raj`), paired with `0.00%` EER calibrations on `N=10` public (`0.5315`) and `N=3` in-domain Indian (`heet`, `paras`, `yogendar` -> `0.5774`) voices.
  - Hard threshold rejection `@ 0.5774` (`social_v2 33.3%` [`25.0%` `@ 0.5315`], `social_targeted 8.3%`, `social_yt_eval 100.0%` [`N=1`], `afftdnBPDA 25.0%`, `subwin2x4p0s 25.0%`, `loudnormRMS 16.7%`, and `gate3_whatsapp 0.0%` vs. `0.10623` mean drop / `75.9%` mean retention / `+0.08112` mean net gain), single-clip `jyot` denoiser recovery (`94.1%` `ffmpeg_afftdn`), and diffusion purifiers (`De-AntiFake` / `VocalBridge`) motivate pairing passive shielding with Exposure Audit + Family Safe-Word.
  - 5-friend blind poll status: **`TBD (same-speaker pack regeneration & 5-friend poll in progress)`**.
- **Pre-Verified Jan 1, 2027 Production Infrastructure (`vaxmedia-app` Clean-Room Start):**
  - **Docker Hub (`heet89`)** & **Vercel (`heet89`, Hobby plan):** Verified active.
  - **Nosana (`fundforaistartup@gmail.com`):** Logged in (`$0.00` balance, pending `$70` GPU grant) + **Nebius (`$25 + $25`)** application in review (28 Dec 2026); Colab read-only Hugging Face secret rotated.

---

## Part 2: 2-Minute Spoken Demo Choreography (Exact Timer Cues)

| Time Window | Screen Visual | Exact Spoken Narrator Cue |
| :--- | :--- | :--- |
| **0:00 – 0:20** | Slide 1 / `showcase.html` Header & Calibrated EER Badges | *"Five seconds of your voice on WhatsApp or YouTube lets open-weight `F5-TTS` clone Indian-accented speech at `0.72` to `0.85` ECAPA similarity — well above our `0.00%`-EER calibrated thresholds on both public (`0.5315`, `N=10`) and in-domain Indian (`0.5774`, `N=3`: `heet`, `paras`, `yogendar`) voices. Standard high-frequency shields get wiped by 16-kilobit Opus; VaxMedia places black-box formant perturbations inside 300-to-3,400 Hz using Hybrid Real-FFmpeg BPDA."* |
| **0:20 – 0:55** | `clean_demo_blind/` & Gate 3 `6-Row` Real WhatsApp Scorecard | *"In our fair `nfe_step=64` blind demo pack, `sample_A` sounds noticeably less like the speaker while `sample_B` keeps slight similarity — our 5-friend blind poll is currently `TBD` with same-speaker pack regeneration and polling in progress. On real mobile WhatsApp across 6 rows covering `ap`, `jyot`, and `raj`, VaxMedia achieved a `0.10623` mean post-WhatsApp drop, `75.9%` mean retention across valid rows (`ap 99.5%`, `jyot 52.3%`, `raj N/A`), `0.8397` shield STOI vs. `0.8656` noise control, and beat equal-SNR noise on 3 out of 3 speakers (`+0.08112` mean net gain, even while strict binary rejection on `gate3_whatsapp` was `0.0%`)."* |
| **0:55 – 1:25** | Ablation Winner (`targeted_subwin2x4p0s`) & Real YouTube Unlisted (`100.0%` Reject `@ 0.5774`) | *"At our `0.5774` Indian EER threshold, hard clone rejection reaches `33.3%` on `social_v2` (`25.0%` at `0.5315`), `25.0%` on both `subwin2x4p0s` and `afftdnBPDA` (`16.7%` on `loudnormRMS`), and `100.0%` on our Real YouTube Unlisted upload (`N=1`) with negligible STOI delta (`0.6944` to `0.6940`). Our winning `targeted_subwin2x4p0s` ablation (`25.75s/clip`) delivered `0.0923` Clean, `0.1218` Instagram, `0.1438` WhatsApp, and `0.0732` YouTube."* |
| **1:25 – 1:45** | Gate 4 Denoiser Chart & Hard-Stop `v3` Ablation | *"We publish every negative and boundary result: `v3` STFT harmonic masking hit `0.99` STOI but failed black-box transfer, and while Gate 4 `N=3` mean denoiser survival was `67.1%` on `ffmpeg_afftdn`, our dashboard flags worst-case single-clip `jyot` recovery at `94.1%`."* |
| **1:45 – 2:00** | Phase 0 Freeze & Jan 1 `vaxmedia-app` Readiness Slide | *"Phase 0 is now frozen with zero stale warnings in `PHASE0_VERIFIED_NUMBERS.md`. Docker Hub and Vercel (`heet89`) are active, Nosana and Nebius GPU credits are queued, and our clean-room `vaxmedia-app` build starts January 1, 2027."* |
