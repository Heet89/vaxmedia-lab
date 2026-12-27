# VaxMedia — 8 Toughest Hackathon Judge Questions & Empirical Answers

*All numbers below come strictly from locked Phase 0 runs (`vaxmedia-lab`, Dec 26–27, 2026). Zero extrapolated or synthetic figures are used.*

---

### Q1. Why did you evaluate on `N=3` speakers (in English `F5TTS_v1_Base`), and why did `ap` (15.89s) underperform in `social_shield_v2`?
- **Honest Statistical & Language Scope (`N=3`, Indian-Accented English):** Phase 0 was designed as a strict pre-hackathon hardware and physics feasibility gate on real Indian-speaker recordings spanning three clip durations: `jyot_real.ogg` (`4.75s`), `raj_real.ogg` (`10.65s`), and `ap_real.ogg` (`15.89s`). While Hindi/Hinglish family voice scams are our motivating real-world threat context, `ai4bharat/IndicF5` hit a `ckpt_path` signature conflict with pinned `f5-tts==1.2.0`, so all locked Phase 0 clones evaluate `F5TTS_v1_Base` synthesizing Indian-accented English (`DEFAULT_BENCHMARK_TEXT`). Every generated report carries an automatic `PRELIMINARY (N < 10)` disclosure until expanded to `N >= 10`.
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

### Q3. Why is Gate 4 average purifier recovery `32.9%`, why is `noisereduce` `-243.8%`, and why did single-speaker `jyot` reach `94.1%`?
- **Exact Accounting (Zero Hiding Behind Unclamped Means):**
  - Across all `N=3` speakers, raw mean Gate 4 attack recovery was **`32.9%` (`67.1%` survival, purified `STOI 0.9325`)** for `ffmpeg_afftdn` and **`23.6%` (`76.4%` survival, purified `STOI 0.9052`)** for neural `speechbrain/metricgan-plus-voicebank`.
  - Meanwhile, `noisereduce` produced **`-243.8%` raw recovery**: when a speaker's baseline shield drop is modest (`>= 0.05` threshold) and non-stationary spectral gating distorts clean vocal formants enough to lower `sim_purified_clone` further, dividing by a small denominator produces a large negative percentage. **That `-243.8%` is unclamped denominator leverage from speech distortion, NOT `>100%` shield survival** — which is why our updated reports and `showcase.html` explicitly compute **clamped `[0%, 100%]` recovery** and **valid-clip ratios (`n_valid / n_total`)** alongside raw means.
  - Most importantly, single-speaker inspection exposes worst-case vulnerability: on `jyot` (`4.75s`), **`ffmpeg_afftdn` recovered `94.1%` (`5.9%` survival)** and **`metricgan_plus` recovered `56.8%` (`43.2%` survival)**, which got partially averaged down in the unweighted 3-speaker mean.
- **Physical Explanation & Engineering Consequence:** Adaptive Wiener-FFT filters (`afftdn=nf=-25`) estimate a noise floor across short frames and strip steady inter-formant energy on short clips. Because an adaptive attacker *can* recover `94.1%` on a clip like `jyot`, our showcase dashboard surfaces worst-case clip recovery directly on the Gate 4 KPI card (`warn` state) and we pair passive shielding with Exposure Auditing and Family Safe-Word verification.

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
2. **Exact Equal-SNR Random Noise Control (`<= 0.0002 dB` Pre-Channel & Verified Post-WhatsApp):**
   - To prove our drop is structured adversarial disruption rather than "just adding noise," every speaker clip is paired with a binary-search-calibrated (`36` iterations) speech-shaped pink `300–3,400 Hz` noise control quantized to PCM16 on disk within `<= 0.1 dB` tolerance (realized max discrepancy **`0.0002 dB`**).
   - Every headline metric reports **`net_adv_gain = drop_shield - drop_noise_ctrl`**: `+0.1771` on Instagram AAC 96k and `+0.1119` on simulated WhatsApp Opus 16k in `v2`, `12/12` positive rows in `social_shield_targeted`, **and `+0.0811` mean `net_gain_vs_noise` (`3/3` speakers positive) in our Dec 27 6-file real-phone WhatsApp `gate3_eval/` run** (`ap: +0.02925`, retention `99.5%`, STOI `0.8495` vs. noise `0.8803`; `jyot: +0.15053`, retention `52.3%`, STOI `0.7870` vs. noise `0.8015`; `raj: +0.06359`, STOI `0.8827` vs. noise `0.9150` — verify `raj` & 6-file mean retention directly from `gate3_eval/gate3_results.csv`).

---

### Q6. Why is Gate 1 EER calibration `PENDING`, why is `jyot`'s baseline `0.7578` vs `0.7222`, and does `0.5300` prove clone failure?
- **Why Gate 1 is `PENDING`:** Unbiased Equal Error Rate (EER) calibration (`gate1_calibrate.py` in `SEPARATE_UTTERANCE` mode) requires at least two independent utterances per speaker (`<speaker>_ref.*` and `<speaker>_real.*`). Splitting a single clip (`SPLIT_SAME_CLIP_BIASED`) leaks identical room/channel noise floor into genuine pairs, inflating same-speaker scores. Rather than publish a biased EER as ground truth, our pipeline marks Gate 1 `PENDING`.
- **Why `jyot` Unprotected Baseline Is `0.7578` in `run_test.py` and `0.7222` in `social_v2` / Demo Kit Track 03:** Both scores are real held-out `ECAPA-TDNN` measurements on `F5TTS_v1_Base` clones; flow-matching ODE synthesis is stochastic across independent runs (`social_v2` and `social_targeted` Stage B yielded `sim_orig = 0.7222`, e.g., `0.31651 + 0.40565 = 0.72216`).
- **Honest Interpretation of `0.5300` / `0.4561` vs. `0.31651`:** In `run_test.py`, genuine split-half same-speaker similarity averaged **`0.6755`** and **different-speaker impostor pairs averaged `0.3201`** (`jyot vs raj = 0.3083`). While `social_shield_targeted` on WhatsApp pushed `jyot` down to **`0.31651` (`< 0.3201` impostor mean)**, `social_shield_v2` Clean (`0.5300`) and post-WhatsApp (`0.4561`) sit **between** the `0.3201` impostor floor and `0.6755` same-speaker mean. Therefore, a drop to `0.5300` proves significant embedding degradation (`-0.1922`), **not** guaranteed perceptual clone failure — unbiased Gate 1 EER calibration, **Clone Rejection Rate (%)**, and blind human listening tests are required next.

---

### Q7. Why is this Phase 0 repository (`vaxmedia-lab`) separate from your Jan 1 production repository (`vaxmedia-app`)?
- **Strict Hackathon Fresh-Code Compliance:** Competitions enforcing a Jan 1 fresh-repository rule require all product application code (FastAPI backend, frontend UI, Docker orchestration, GPU worker integration) to be authored from scratch within the official competition window.
- **Scientific De-Risking Before UI Engineering:** `vaxmedia-lab` contains **zero** web UI, FastAPI, or product code. It serves strictly as our pre-hackathon acoustic physics & red-team benchmark suite — proving real mobile WhatsApp differential survival (`3/3` positive `net_gain_vs_noise`, mean `+0.0811`) and documenting negative ablations (`v3` STFT masking) before writing line 1 of the fresh product repository on Jan 1, 2027.

---

### Q8. If a creator shields an Instagram Reel or YouTube Short, what happens to video and audio quality?
- **Video Stream Bitstream Copy (`-c:v copy`):** Both `social_shield_v2.py` and `social_shield_targeted.py` include `remux_protected_video`, which copies the original H.264/HEVC video stream untouched (`-map 0:v:0 -map 1:a:0 -c:v copy`) while encoding the shielded audio track to `-c:a aac -b:a 192k -movflags +faststart`. Video frames are not re-encoded.
- **Current Verification Boundary (Cascaded AAC Disclosure):** So far, `.mp4` remuxing has been verified in `--dry_run` self-tests (`verify_video_remux_dry_run`), while `--eval_platforms` transcoded directly from lossless PCM16 WAVs to `AAC 96k/128k + loudnorm`. Because exporting an `.mp4` at `AAC 192k` and then uploading to Instagram/YouTube introduces **cascaded AAC compression (`AAC 192k -> platform loudnorm + AAC 96k/128k`)** (and audio retains mild `--eps 0.020` background hiss), end-to-end real YouTube/Instagram video upload-download verification is an explicit next validation gate rather than an already-completed proof.
