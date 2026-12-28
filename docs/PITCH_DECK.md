# VaxMedia — 8-Slide Hackathon Pitch Deck & 2-Minute Demo Script

*Empirical Base: Phase 0 Frozen Closeout (`vaxmedia-lab` & `PHASE0_VERIFIED_NUMBERS.md`, Dec 28–29, 2026 | `StaleWarnings=0`) | Clean-Room Production Build: Starts Jan 1, 2027 (`vaxmedia-app`)*

---

## Part 1: 8-Slide Pitch Deck Outline

### Slide 1 — The 5-Second Voice Scam Crisis & Verified Threat Baseline
- **Problem:** Zero-shot flow-matching voice cloners (`F5-TTS`) turn a single **4.75–15.89 second** WhatsApp voice note or Instagram/YouTube clip into a high-similarity voice clone for family/creator impersonation scams (targeting Hindi/Hinglish and Indian-English speakers).
- **Calibrated Held-Out `ECAPA-TDNN` Verifier (`0.00%` EER on Both Public & Indian Voices):**
  - **Public Calibration (`N=10` speakers):** EER Threshold **`0.5315`** (`EER = 0.00%`, `ROC-AUC = 1.0000`; Mean Genuine **`0.8016`** vs. Mean Impostor **`0.1305`**).
  - **Indian Voice Calibration (`gate1_indian_n3/gate1_threshold.json`, `N=3`):** EER Threshold **`0.5774`** (`EER / FAR / FRR = 0.00%`, `ROC-AUC = 1.0000`; Mean Genuine **`0.8025`** vs. Mean Impostor **`0.2054`**, separation gap **`+0.5971`**).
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

### Slide 4 — Multi-Platform, Ablation Winner & Clone Rejection Results
- **Mode A — `social_shield_v2` (`--eps 0.020`, Validated Baseline | `25.0%` Hard EER Reject @ `0.5315`):**
  - **Clean Direct:** Clone drop **`+0.0811`**, `net_adv_gain` **`+0.0580`**, STOI **`0.9372`**.
  - **WhatsApp Opus 16k:** Clone drop **`+0.1826`**, `net_adv_gain` **`+0.1119`**, STOI **`0.9208`**.
  - **Instagram AAC 96k + Loudnorm:** Clone drop **`+0.1745`**, `net_adv_gain` **`+0.1771`**, STOI **`0.9092`**.
  - **YouTube AAC 128k + Loudnorm:** Clone drop **`+0.0913`**, `net_adv_gain` **`+0.0902`**, STOI **`0.9096`**.
- **Mode B — `social_shield_targeted` (`--lambda_target 1.0` | `8.3%` Hard EER Reject @ `0.5315`):**
  - Achieved **`12/12` positive `net_adv_gain` rows** across all 3 speakers and 4 platforms (`STOI 0.8876–0.9441`, Clean SNR `23.27–25.34 dB`), pushing `jyot` WhatsApp clone similarity to **`0.31651`** (`drop = +0.40565`, `net_adv_gain = +0.2725`).
- **Winning 1-Change Ablation — `random_subwindows` (`targeted_subwin2x4p0s`, `25.75s/clip`):**
  - Sampling `2 x 4.0s` random sub-windows directly on the full waveform tensor (zero chunk-boundary stitching) delivered strong cross-platform gains: **Clean `0.0923`** | **Instagram `0.1218`** | **WhatsApp `0.1438`** | **YouTube `0.0732`**.
- **Real YouTube Perceptual Fidelity:** Real YouTube upload evaluation measured **YouTube STOI `0.6944 -> 0.6940`** (`-0.0004` delta — negligible speech intelligibility impact).

---

### Slide 5 — Real Mobile WhatsApp (Gate 3) & Adaptive Denoiser Red-Team (Gate 4)
- **Gate 3 — Real Mobile WhatsApp Voice-Note Forward (`6 rows` across `ap`, `jyot`, `raj` on `REAL_WHATSAPP`):**
  - **Differential Survival (`PASS`):** **`+0.0811` mean `net_gain_vs_noise` (`3/3` speakers positive vs. real post-WhatsApp Equal-SNR noise control)** — `ap: +0.02925` (`STOI 0.8495` vs. noise `0.8803`), `jyot: +0.15053` (`STOI 0.7870` vs. noise `0.8015`), `raj: +0.06359` (`STOI 0.8827` vs. noise `0.9150`).
  - **Relative Drop vs. Hard EER Threshold:** Delivered **`+0.1542`** relative similarity drop (**`99.5%`** retention baseline), while hard rejection at the strict `0.5315` public EER threshold was **`0.0%`** (re-audited cleanly on CPU at `0.5774` Indian EER with `StaleWarnings=0`).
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
  - **5-Friend Blind Listening Poll Match %:** **`TBD — pending 5-friend blind poll replies`**.
- **100% Offline Judge Showcase (`showcase.html` on `jyot`, `6/6` tracks `READY` + `-c:v copy` `.mp4` Remuxer):**
  - Auditions unprotected (`0.7222`) -> pre-upload Shield v2 (`0.5300`) -> post-real-WhatsApp (`0.4561`), alongside creator `-c:v copy -c:a aac -b:a 192k` video remuxing (real YouTube STOI `0.6944 -> 0.6940`).

---

### Slide 8 — Phase 0 Freeze, Honest Boundaries & Jan 1 Readiness (`vaxmedia-app`)
- **Transparent Phase 0 Boundaries (`PHASE0_VERIFIED_NUMBERS.md`, `StaleWarnings=0`):**
  - Indian end-to-end shield cohort is `N=3` (`ap`, `jyot`, `raj`), paired with `0.00%` EER calibrations on `N=10` public (`0.5315`) and `N=3` Indian (`0.5774`) voices.
  - Hard threshold rejection @ `0.5315` (`25.0%` `v2`, `8.3%` `Targeted`, `0.0%` `gate3_whatsapp` vs. `+0.1542` relative drop / `99.5%` retention), single-clip `jyot` denoiser recovery (`94.1%` `ffmpeg_afftdn`), and diffusion purifiers (`De-AntiFake` / `VocalBridge`) motivate pairing passive shielding with Exposure Audit + Family Safe-Word.
  - 5-friend blind poll match percentage is **`TBD — pending 5-friend blind poll replies`**.
- **Pre-Verified Jan 1, 2027 Production Infrastructure (`vaxmedia-app` Clean-Room Start):**
  - **Docker Hub (`heet89`)** & **Vercel (`heet89`, Hobby plan):** Verified active.
  - **Nosana (`fundforaistartup@gmail.com`):** Logged in (`$0.00` balance, pending `$70` GPU grant) + **Nebius (`$25 + $25`)** application in review (28 Dec 2026); Colab read-only Hugging Face secret rotated.

---

## Part 2: 2-Minute Spoken Demo Choreography (Exact Timer Cues)

| Time Window | Screen Visual | Exact Spoken Narrator Cue |
| :--- | :--- | :--- |
| **0:00 – 0:20** | Slide 1 / `showcase.html` Header & Calibrated EER Badges | *"Five seconds of your voice on WhatsApp or YouTube lets open-weight `F5-TTS` clone Indian-accented speech at `0.72` to `0.85` ECAPA similarity — well above our `0.00%`-EER calibrated thresholds on both public (`0.5315`, `N=10`) and Indian (`0.5774`, `N=3`) voices. Standard high-frequency shields get wiped by 16-kilobit Opus; VaxMedia places black-box formant perturbations inside 300-to-3,400 Hz using Hybrid Real-FFmpeg BPDA."* |
| **0:20 – 0:55** | `clean_demo_blind/` (`reference_original.wav`, `sample_A.wav`, `sample_B.wav`) & `showcase.html` (`jyot`) | *"In our fair `nfe_step=64` blind demo pack, `sample_A` sounds noticeably less like the speaker while `sample_B` keeps slight similarity — our 5-friend blind poll tally is currently `TBD` awaiting final replies. On real mobile WhatsApp across 6 rows covering `ap`, `jyot`, and `raj`, VaxMedia beat post-WhatsApp equal-SNR noise controls on 3 out of 3 speakers (`+0.0811` mean net gain; `+0.1542` relative drop at `99.5%` retention, even where strict `0.5315` hard rejection was `0.0%`)."* |
| **0:55 – 1:25** | Ablation Winner (`targeted_subwin2x4p0s`) & YouTube STOI (`0.6944 -> 0.6940`) | *"Our winning 1-change ablation — `random_subwindows` (`targeted_subwin2x4p0s` at `25.75` seconds per clip) — solved long-clip dilution across Clean (`0.0923`), Instagram (`0.1218`), WhatsApp (`0.1438`), and YouTube (`0.0732`), while real YouTube upload testing showed negligible intelligibility impact (`0.6944` to `0.6940` STOI)."* |
| **1:25 – 1:45** | Gate 4 Denoiser Chart & Hard-Stop `v3` Ablation | *"We publish every negative and boundary result: `v3` STFT harmonic masking hit `0.99` STOI but failed black-box transfer, and while Gate 4 `N=3` mean denoiser survival was `67.1%` on `ffmpeg_afftdn`, our dashboard flags worst-case single-clip `jyot` recovery at `94.1%`."* |
| **1:45 – 2:00** | Phase 0 Freeze & Jan 1 `vaxmedia-app` Readiness Slide | *"Phase 0 is now frozen with zero stale warnings in `PHASE0_VERIFIED_NUMBERS.md`. Docker Hub and Vercel (`heet89`) are active, Nosana and Nebius GPU credits are queued, and our clean-room `vaxmedia-app` build starts January 1, 2027."* |
