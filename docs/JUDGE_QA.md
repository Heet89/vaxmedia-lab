# VaxMedia — 8 Toughest Hackathon Judge Questions & Empirical Answers

*All numbers below come strictly from locked Phase 0 runs (`vaxmedia-lab`, Dec 26, 2026). Zero extrapolated or synthetic figures are used.*

---

### Q1. Why did you evaluate on `N=3` speakers, and why did `ap` (15.89s) underperform in `social_shield_v2`?
- **Honest Statistical Scope (`N=3`):** Phase 0 was designed as a strict pre-hackathon hardware and physics feasibility gate on real recordings spanning three distinct clip durations: `jyot_real.ogg` (`4.75s`), `raj_real.ogg` (`10.65s`), and `ap_real.ogg` (`15.89s`). Every generated report (`PHASE0_REPORT.md`, `EVIDENCE_PACK.md`, `showcase.html`) carries an automatic `PRELIMINARY (N < 10)` disclosure until our cohort expands to `N >= 10`.
- **Why `ap` (`15.89s`) weakened in `v2`:** In `social_shield_v2`, `WavLMForXVector` pools frame features across the entire utterance into a single utterance-level speaker vector before computing repulsion gradients. Over a `15.89s` clip (`3.3x` longer than `jyot`'s `4.75s`), per-frame PGD gradients dilute across time, leaving cleaner sub-spans that `F5-TTS` can exploit during flow-matching conditioning.
- **How `social_shield_targeted` improved consistency:** Switching from untargeted orthogonal repulsion to **distant real-speaker decoy attraction** (`--lambda_target 1.0`, pulling each speaker toward `argmin cos_sim(emb_i, emb_j)`) gave the optimizer coherent vocal-tract formant targets rather than diffuse repulsion. As a result, **`social_shield_targeted` achieved `12/12` positive `net_adv_gain` rows** across all 3 speakers and all 4 platforms — lifting `ap` into positive net adversarial gain across `Clean (+0.0057)`, `WhatsApp (+0.0035)`, `Instagram (+0.040)`, and `YouTube (+0.0635)`, though long-clip margins remain smaller than 5s clips.

---

### Q2. Why did you hard-stop `social_shield_v3` (STFT Harmonic Frequency Masking + 4s Chunking)?
- **What we tested:** At `--eps 0.020`, `v2` exhibits a slight audible background hiss. In `v3`, we built a soft time-frequency STFT magnitude mask concentrating perturbation energy strictly underneath the speaker's own harmonic peaks (`300–3,400 Hz`), combined with `4.0s` overlapping Hann-windowed chunks and `afftdn`-in-the-loop BPDA.
- **What the data proved:**
  - At `--eps 0.020`, `v3` sounded virtually indistinguishable from clean studio audio (`STOI 0.9453–0.9961`, `SNR 23.63–26.13 dB`), **but `11/12` platform rows produced negative `net_adv_gain`** against held-out `F5-TTS` + `ECAPA-TDNN`.
  - Pushing budget to `--eps 0.045 --lr 0.005` introduced audible artifacts on `ap` (`SNR 17.77–19.67 dB`), yet **`12/12` rows still had negative `net_adv_gain`** (`-0.0228` to `-0.1972`).
- **Why we locked the Hard-Stop:** Zero-shot flow-matching cloners like `F5-TTS` condition on coarse Mel-filterbank envelopes rather than fine within-harmonic phase. When perturbations hide strictly under existing harmonic peaks, the macro Mel formant envelope stays intact and black-box transfer collapses. Publishing this negative ablation proves our Quality-vs-Transferability trade-off is grounded in real measurements rather than cherry-picked runs.

---

### Q3. Why is Gate 4 average purifier recovery `32.9%`, while single-speaker `jyot` recovery reached `94.1%`?
- **Exact Accounting (Zero Hiding Behind Means):**
  - Across all `N=3` speakers, the mean Gate 4 attack recovery was **`32.9%` (`67.1%` shield survival, purified `STOI 0.9325`)** for `ffmpeg_afftdn`, **`23.6%` (`76.4%` shield survival, purified `STOI 0.9052`)** for neural `speechbrain/metricgan-plus-voicebank`, and **`-243.8%`** for `noisereduce` (spectral gating distorted clean speech cues and hurt the attacker's clone further).
  - However, per-speaker inspection shows high variance: on `jyot` (`4.75s`, which had the largest unpurified shield drop), `ffmpeg_afftdn` recovered **`94.1%`** of the suppressed similarity and `metricgan_plus` recovered **`56.8%`**.
- **Physical Explanation & Engineering Consequence:** Stationary/adaptive Wiener-FFT filters (`afftdn=nf=-25`) estimate a noise floor across short frames and partially attenuate steady mid-band energy between formants on short utterances. Because a determined attacker *can* run `afftdn` or `MetricGAN+` on short clips, we explicitly classify Gate 4 as **`MODERATE PURIFIER RECOVERY (25%–50%)`** and never market passive waveform shielding as mathematically unbreakable standalone security — pairing it with Exposure Risk Auditing and out-of-band Family Safe-Word verification.

---

### Q4. What happens against generative diffusion purifiers (`De-AntiFake`, `VocalBridge`) or closed-source commercial cloners (e.g., ElevenLabs)?
- **Generative Diffusion / Re-Synthesis Purifiers (`De-AntiFake`, `VocalBridge`):** An adversary using a heavy speech-to-speech diffusion purifier or ASR-to-TTS bottleneck essentially re-synthesizes clean speech from latent phonetic units, which can strip bounded `L_inf` waveform perturbations (often at the cost of washing out fine speaker prosody too). We explicitly disclose `De-AntiFake` and `VocalBridge` as untested upper-bound threats in every report and UI banner.
- **Unseen / Commercial Cloners:** Although we did not test paid closed APIs in Phase 0, `F5TTS_v1_Base` was treated with **100% black-box isolation** (zero weights, zero Mel extractor code, and zero gradients shared with our `WavLM` surrogate). Transfer succeeded because our 3-scale (`256 / 512 / 1024`) Log-Mel + vocal-tract formant disruption perturbs the physical `300–3,400 Hz` F1/F2/F3 resonances that *any* acoustic zero-shot voice cloner must read to infer speaker identity.

---

### Q5. How do you prove you didn't cheat or overfit to `ECAPA-TDNN` or `F5-TTS`?
1. **Code-Level Architectural Air-Gap (`AGENTS.md` Rule #3 & #4):**
   - Stage A loads **only** `microsoft/wavlm-base-plus-sv`, exports final PCM16 `.wav` files to disk, and flushes GPU memory (`del surrogate`, `gc.collect()`, `torch.cuda.empty_cache()`).
   - Stage B loads `F5TTS_v1_Base` onto a clean GPU and synthesizes clones solely from the saved `.wav` files on disk.
   - Stage C loads `speechbrain/spkrec-ecapa-voxceleb` solely to score cosine similarity on the synthesized `.wav` files. Neither `F5-TTS` nor `ECAPA-TDNN` is ever imported or instantiated during Stage A optimization.
2. **Exact Equal-SNR Random Noise Control (`<= 0.0002 dB`):**
   - To prove our drop is structured adversarial disruption rather than "just adding noise," every speaker clip is paired with a binary-search-calibrated (`36` iterations) speech-shaped pink `300–3,400 Hz` noise control quantized to PCM16 on disk within `<= 0.1 dB` tolerance (realized max discrepancy **`0.0002 dB`**).
   - Every headline metric reports **`net_adv_gain = drop_shield - drop_noise_ctrl`** (e.g., `+0.1771` on Instagram AAC 96k and `+0.1119` on WhatsApp Opus 16k in `v2`, and `12/12` positive rows in `social_shield_targeted`).

---

### Q6. Why is Gate 1 EER calibration marked `PENDING`, and how do we interpret `0.3165` without it?
- **Why Gate 1 is `PENDING`:** Unbiased Equal Error Rate (EER) calibration (`gate1_calibrate.py` in `SEPARATE_UTTERANCE` mode) requires at least two independent recordings spoken in different sessions/sentences per speaker (`<speaker>_ref.*` and `<speaker>_real.*`). Splitting a single recording in half (`SPLIT_SAME_CLIP_BIASED`) leaks identical room acoustics and microphone noise floor into genuine pairs, artificially inflating same-speaker scores. Rather than publish a biased threshold as ground truth, our pipeline honestly marks Gate 1 `PENDING`.
- **Empirical Anchor from Baseline (`run_test.py`):** On our held-out `ECAPA-TDNN` verifier, genuine split-half same-speaker similarity averages **`0.6755`** (`ap: 0.8086`, `jyot: 0.6502`, `raj: 0.5678`), unprotected `F5-TTS` clones score **`0.7578–0.8498`**, and **different-speaker impostor pairs average `0.3201`** (`jyot vs raj = 0.3083`, separation gap `0.3555`). Pushing `jyot`'s post-WhatsApp Targeted clone down to **`0.31651`** places the attacker's clone right at the different-speaker impostor floor (`< 0.3201`).

---

### Q7. Why is this Phase 0 repository (`vaxmedia-lab`) separate from your Jan 1 production repository (`vaxmedia-app`)?
- **Strict Hackathon Fresh-Code Compliance:** Competitions enforcing a Jan 1 fresh-repository rule require all product application code (FastAPI backend, frontend UI, Docker orchestration, GPU worker integration) to be authored from scratch within the official competition window.
- **Scientific De-Risking Before UI Engineering:** `vaxmedia-lab` contains **zero** web UI, FastAPI, or product code. It serves strictly as our pre-hackathon acoustic physics & red-team benchmark suite — proving what survives real WhatsApp Opus (`99.5%` retention) and what fails (`v3` STFT masking) before writing line 1 of the fresh product repository on Jan 1, 2027.

---

### Q8. If a creator shields an Instagram Reel or YouTube Short, doesn't re-exporting degrade their video quality?
- **Zero Video Re-Encoding (`-c:v copy`):** Both `social_shield_v2.py` and `social_shield_targeted.py` include a lossless video stream remuxer (`remux_protected_video`).
- **How it works:** FFmpeg demuxes only the audio stream from `.mp4` / `.mov`, runs Stage A mid-band BPDA voice shielding at 16/24 kHz, and remuxes the protected audio (`-c:a aac -b:a 192k -movflags +faststart`) directly alongside the untouched original H.264/HEVC video bitstream (`-map 0:v:0 -map 1:a:0 -c:v copy`). Video frames suffer **zero** generation loss and remuxing completes in milliseconds after audio shielding.
