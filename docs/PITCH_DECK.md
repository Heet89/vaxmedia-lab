# VaxMedia — 8-Slide Hackathon Pitch Deck & 2-Minute Demo Script

*Empirical Base: Phase 0 Locked Validation (`vaxmedia-lab`, Dec 26, 2026) | Clean-Room Production Build: Starts Jan 1, 2027 (`vaxmedia-app`)*

---

## Part 1: 8-Slide Pitch Deck Outline

### Slide 1 — The 5-Second Voice Scam Crisis
- **Problem:** Zero-shot flow-matching voice cloners (`F5-TTS`) turn a single **4.75–15.89 second** WhatsApp voice note or Instagram Reel into a high-similarity Hindi/Hinglish emergency scam call.
- **Measured Baseline Threat (`N=3` speakers):** Unprotected `F5TTS_v1_Base` clones achieve **`0.7578–0.8498`** held-out `ECAPA-TDNN` cosine similarity (`ap: 0.8498`, `jyot: 0.7578`, `raj: 0.7696`) — exceeding our dataset's same-speaker split-half mean (`0.6755`, vs. `0.3201` different-speaker baseline).
- **Goal:** Proactively shield voice notes and creator `.mp4` Reels *before* upload so real social-media compression leaves human speech clear while breaking zero-shot voice cloning.

---

### Slide 2 — Why Existing Voice Defenses Die on Social Media
- **Failure Mode 1 — High-Frequency Adversarial Hiss (>4 kHz):** Standard adversarial audio perturbations concentrate above 4 kHz and are stripped instantly by **WhatsApp Opus 16 kbps VoIP** low-pass framing or basic spectral gating.
- **Failure Mode 2 — Passive Audio Watermarks:** Flow-matching cloners (`F5-TTS`) do **not** splice reference waveforms; they synthesize brand-new waveforms from Mel conditioning, destroying reference-clip watermarks unless scammer-run open-weight models cooperate (they do not).
- **Failure Mode 3 — White-Box Lab Benchmarks:** Many academic papers optimize directly against the same speaker encoder used for evaluation, inflating lab scores that collapse on unseen cloners.

---

### Slide 3 — VaxMedia Black-Box + Hybrid Real-Codec BPDA Architecture
- **Strict Zero-Cheating Black-Box Separation:**
  - **Surrogate Only (Stage A):** `microsoft/wavlm-base-plus-sv` speaker repulsion (or distant-speaker decoy attraction) + **3-scale differentiable Log-Mel & formant disruption** (STFT windows `256 / 512 / 1024` in `250–3,600 Hz`).
  - **Strictly Held-Out Red-Team (Stages B & C):** `F5TTS_v1_Base` cloner and `speechbrain/spkrec-ecapa-voxceleb` verifier **never** appear in PGD gradients or loss functions.
- **Psychoacoustic Mid-Band Placement:** Perturbations are projected into a **`300–3,400 Hz` raised-cosine vocal-formant bandpass** gated by short-time RMS speech activity (zero hiss in silent pauses; `>8 kHz` air preserved at 24 kHz export).
- **Hybrid Real-FFmpeg BPDA + Purifier-Aware EOT:** Every step runs differentiable low-pass/LUFS/Wiener-gate EOT; every `--bpda_every` steps runs a **real FFmpeg codec round-trip** (`libopus 16k VoIP`, `aac 96k + loudnorm`, `aac 128k + loudnorm`) phase-aligned via FFT cross-correlation (`align_signals_xcorr`) with Straight-Through Estimator gradients.
- **Equal-SNR Scientific Control:** Every shielded clip is benchmarked against a speech-shaped pink mid-band random noise control matched within **`<= 0.0002 dB`** on disk.

---

### Slide 4 — Multi-Platform & Targeted Decoy Results (`N=3`, 4 Platforms)
- **Mode A — `social_shield_v2` (`--eps 0.020`, Validated Main Baseline):**
  - **Clean Direct:** Clone drop **`+0.0811`**, `net_adv_gain` **`+0.0580`** over equal-SNR noise, STOI **`0.9372`**.
  - **WhatsApp Opus 16k:** Clone drop **`+0.1826`**, `net_adv_gain` **`+0.1119`**, STOI **`0.9208`**.
  - **Instagram AAC 96k + Loudnorm:** Clone drop **`+0.1745`**, `net_adv_gain` **`+0.1771`**, STOI **`0.9092`**.
  - **YouTube AAC 128k + Loudnorm:** Clone drop **`+0.0913`**, `net_adv_gain` **`+0.0902`**, STOI **`0.9096`**.
  - *Strongest peak:* `jyot` reached `net_adv_gain` **`+0.4029` (IG)**, **`+0.3307` (WA)**, and **`+0.1981` (Clean)** with mild background hiss at `--eps 0.020`.
- **Mode B — `social_shield_targeted` (`--eps 0.020`, `--lambda_target 1.0`, Distant-Speaker Decoy):**
  - Pulls embeddings toward the farthest real speaker (`argmin cos_sim(emb_i, emb_j)`), achieving **`12/12` positive `net_adv_gain` rows** across all 3 speakers (`ap`, `jyot`, `raj`) and all 4 platforms (`STOI 0.8876–0.9441`, Clean SNR `23.27–25.34 dB`).
  - Pushed `jyot` WhatsApp clone similarity down to **`0.31651`** (`drop = +0.40565`, `net_adv_gain = +0.2725`) — **below the `0.3201` different-speaker baseline**.

---

### Slide 5 — Real Phone WhatsApp (Gate 3) & Adaptive Denoiser Red-Team (Gate 4)
- **Gate 3 — Real Mobile WhatsApp Voice-Note Forward (`PASS`):**
  - Forwarded through real mobile WhatsApp devices (`.ogg` / `.mp4` containers audited via `ffprobe` and lag-aligned via `xcorr`).
  - **Mean Post-WhatsApp Clone Drop:** **`+0.1542`** | **Protection Retention:** **`99.5%`** | **Mean Aligned STOI:** **`0.8397`**.
- **Gate 4 — 3-Tier Adaptive Purifier Attack (`MODERATE PURIFIER RECOVERY: 25%–50%` on `N=3` mean):**
  - `ffmpeg_afftdn` (telecom FFT denoiser): **`32.9%` avg recovery / `67.1%` shield survival** (purified STOI `0.9325`).
  - `speechbrain/metricgan-plus-voicebank` (neural enhancer): **`23.6%` avg recovery / `76.4%` shield survival** (purified STOI `0.9052`).
  - `noisereduce` (spectral gating): **`-243.8%` avg recovery** (over-attenuated vocal formants and degraded cloner similarity further).

---

### Slide 6 — Scientific Honesty: Why We Hard-Stopped `v3` STFT Harmonic Masking
- **Hypothesis Tested (`social_shield_v3`):** Constrain perturbations strictly under clean STFT harmonic peaks + 4.0s overlapping Hann chunks to eliminate the mild `--eps 0.020` background hiss of `v2`.
- **Measured Outcome (HARD-STOP Ablation):**
  - At `--eps 0.020`: Ear-check achieved zero audible hiss (`STOI 0.9453–0.9961`, `SNR 23.63–26.13 dB`), **but `11/12` rows yielded negative `net_adv_gain`**.
  - At `--eps 0.045 --lr 0.005`: Audible artifacts appeared on `ap` (`SNR 17.77–19.67 dB`), yet **`12/12` rows remained negative `net_adv_gain`** (`-0.0228` to `-0.1972`).
- **Key Physics Finding:** Hiding perturbations strictly beneath a speaker's existing harmonic peaks leaves the macro vocal-tract spectral envelope intact for `F5-TTS` Mel conditioning. Disrupting zero-shot flow-matching cloners **requires** inter-harmonic formant energy (`v2` / `Targeted`), establishing a transparent Quality-vs-Transferability law.

---

### Slide 7 — Live Judge Listening Demo & Lossless Creator `.mp4` Workflow
- **100% Offline Judge Listening Deck (`showcase.html` on speaker `jyot`, `6/6` tracks `READY`):**
  1. `03_clone_from_original.wav` -> Unprotected `F5-TTS` clone locks onto speaker (`ECAPA = 0.7222`).
  2. `04_clone_from_shielded_v2.wav` -> Same attack on `v2` protected voice collapses (`ECAPA = 0.5300`).
  3. `05_clone_after_real_whatsapp.wav` -> Attack *after* real phone WhatsApp forwarding stays broken (`ECAPA = 0.4561`).
- **Zero-Frame-Loss Creator Video Protection:** Creators drop an `.mp4` / `.mov` Reel; VaxMedia extracts and shields the voice track, then remuxes via `ffmpeg -c:v copy -c:a aac -b:a 192k` — **zero video re-encoding, zero pixel degradation**.

---

### Slide 8 — Honest Boundaries & Clean-Room Jan 1 Production Roadmap
- **Transparent Phase 0 Boundaries:**
  - Preliminary sample size (`N=3`: `4.75s`, `10.65s`, `15.89s`); long 15.89s `ap` clip shows weaker `v2` drop (`social_shield_targeted` restores `4/4` positive platforms on `ap`, up to `+0.0635` on YouTube).
  - Post-WhatsApp `noise_ctrl` clips (`*_wat_noise_ctrl.mp4`) are uploaded and queued for differential Gate 3 noise-margin scoring; Gate 1 separate-utterance (`_ref` + `_real`) EER calibration is `PENDING`.
  - Single-speaker Gate 4 variance (`jyot` showed `94.1%` `ffmpeg_afftdn` and `56.8%` `metricgan_plus` recovery despite `67.1%–76.4%` 3-speaker mean survival), and heavy diffusion purifiers (`De-AntiFake` / `VocalBridge`) remain an active threat boundary.
- **Jan 1, 2027 Clean-Room Build (`vaxmedia-app`):** Fresh hackathon repository launching a 2-Tab FastAPI + Web Creator Studio (`Standard v2` + `Targeted Decoy` modes + lossless `.mp4` Reel export + Nosana GPU worker deployment) paired with an out-of-band Family Safe-Word protocol for historical public recordings.

---

## Part 2: 2-Minute Spoken Demo Choreography (Exact Timer Cues)

| Time Window | Screen Visual | Exact Spoken Narrator Cue |
| :--- | :--- | :--- |
| **0:00 – 0:20** | Slide 1 / `showcase.html` Header & Top 4 KPI Cards | *"Five seconds of your voice on WhatsApp or Instagram is enough for open-weight `F5-TTS` to clone you in Hindi with `0.76` to `0.85` ECAPA similarity. Most voice shields inject high-frequency hiss that WhatsApp's 16-kilobit Opus codec strips right off. VaxMedia embeds black-box formant perturbations inside the 300-to-3,400 Hz speech band — trained through real FFmpeg Opus and AAC codecs via Hybrid BPDA."* |
| **0:20 – 0:55** | `showcase.html` 6-Track Audio Grid (`jyot`: play 2s of Track 01 -> Track 02 -> Track 03 -> Track 04 -> Track 05) | *"Let's hear real held-out results on our offline Judge Showcase — zero F5-TTS or ECAPA weights were touched during optimization. Track 01 is the clean original; Track 02 is VaxMedia Shield v2 at 0.937 STOI. Track 03 is an F5-TTS scam clone from the unprotected voice — `0.7222` similarity. Now listen to Track 04, cloned from our shielded voice — similarity drops to `0.5300`. And Track 05 is cloned AFTER forwarding through a real mobile WhatsApp chat — `0.4561` similarity, retaining `99.5%` of our protection."* |
| **0:55 – 1:25** | `ablation_v2_vs_v3.png` & Multi-Platform Scorecard (`v2` vs `Targeted` vs `v3`) | *"Across WhatsApp, Instagram AAC 96k, and YouTube AAC 128k, our Targeted Distant-Speaker Decoy mode achieved `12 out of 12` positive net gains over equal-SNR random noise calibrated within `0.0002 dB` — pushing WhatsApp clone similarity down to `0.3165`, below the `0.3201` different-speaker baseline. We also show our negative result: when we tested `v3` STFT harmonic-peak masking to remove mild hiss, STOI hit `0.99` but `11 of 12` rows lost black-box transfer, proving inter-harmonic formant energy is essential."* |
| **1:25 – 1:45** | Terminal / Creator `.mp4` Lossless Remux + Gate 4 Denoiser Chart | *"For Instagram and YouTube creators, our `-c:v copy` remuxer shields `.mp4` Reels without re-encoding a single video frame. Against adaptive denoisers in Gate 4, 3-speaker average shield survival held at `67.1%` against `ffmpeg_afftdn` and `76.4%` against neural `MetricGAN+`."* |
| **1:45 – 2:00** | `showcase.html` Yellow Honest Limitations Banner | *"We report every boundary transparently: `N=3` preliminary cohort size, single-speaker denoiser variance, and diffusion purifier limits. This Phase 0 repo locks the acoustic science so our fresh Jan 1 production app builds on verified physics, not guesswork."* |
