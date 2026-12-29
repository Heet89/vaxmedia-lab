# VaxMedia — 8 Toughest Hackathon Judge Questions & Empirical Answers

*All numbers below come strictly from frozen Phase 0 closeout artifacts (`vaxmedia-lab` & `PHASE0_VERIFIED_NUMBERS.md`, Dec 28–29, 2026 | `StaleWarnings=0`). Zero extrapolated or fabricated figures are used.*

---

### Q1. Why did you evaluate on `N=3` Indian speakers (in English `F5TTS_v1_Base`), and how did you fix long-clip (`15.89s` `ap`) dilution?
- **Honest Statistical & Language Scope (`N=3` Indian Red-Team + `N=3` In-Domain Indian EER + `N=10` Public EER):** Phase 0 evaluated end-to-end social-media and real-phone WhatsApp shielding across three real Indian-speaker recordings spanning distinct durations: `jyot_real.ogg` (`4.75s`), `raj_real.ogg` (`10.65s`), and `ap_real.ogg` (`15.89s`), paired with separate-utterance verifier calibrations on both `N=10` public speakers (`0.5315` EER) and `N=3` in-domain Indian speakers (`gate1_indian_n3`: `heet`, `paras`, `yogendar` -> `0.5774` EER). While Hindi/Hinglish family voice scams are our deployment threat context, `ai4bharat/IndicF5` hit a `ckpt_path` signature conflict with pinned `f5-tts==1.2.0`, so all locked Phase 0 clones evaluate held-out `F5TTS_v1_Base` synthesizing Indian-accented English.
- **Why `ap` (`15.89s`) weakened in baseline `v2`:** In `social_shield_v2`, `WavLMForXVector` pools frame features across the entire utterance into one speaker embedding, diluting per-frame PGD gradients on `15.89s` clips (`3.3x` longer than `jyot`'s `4.75s`).
- **Two Verified Fixes (`social_shield_targeted` + Winning `targeted_subwin2x4p0s` Ablation):**
  1. Switching to **distant real-speaker decoy attraction** (`social_shield_targeted`, `--lambda_target 1.0`) achieved **`12/12` positive `net_adv_gain` rows** across all 3 speakers and 4 platforms (`ap`: `Clean +0.0057`, `WA +0.0035`, `IG +0.040`, `YT +0.0635`).
  2. Our controlled 1-change-at-a-time ablation winner — **`random_subwindows` (`targeted_subwin2x4p0s`, `25.75s/clip`, `25.0%` hard reject `@ 0.5774`)** — samples `2 x 4.0s` random sub-windows directly on the full waveform tensor (zero chunk stitching / zero Hann overlap-add), achieving **`Clean 0.0923`**, **`Instagram 0.1218`**, **`WhatsApp 0.1438`**, and **`YouTube 0.0732`** cross-platform scores.

---

### Q2. Why did you hard-stop `social_shield_v3` (STFT Harmonic Frequency Masking + 4s Chunking)?
- **What we tested:** At `--eps 0.020`, `v2` exhibits a slight audible background hiss. In `v3`, we built a soft time-frequency STFT magnitude mask concentrating perturbation energy strictly underneath the speaker's own harmonic peaks (`300–3,400 Hz`), combined with `4.0s` overlapping Hann-windowed chunks and `afftdn`-in-the-loop BPDA.
- **What the data proved:**
  - At `--eps 0.020`, `v3` sounded virtually indistinguishable from clean studio audio (`STOI 0.9453–0.9961`, `SNR 23.63–26.13 dB`), **but `11/12` platform rows produced negative `net_adv_gain`** against held-out `F5-TTS` + `ECAPA-TDNN`.
  - Pushing budget to `--eps 0.045 --lr 0.005` introduced audible artifacts on `ap` (`SNR 17.77–19.67 dB`), yet **`12/12` rows still had negative `net_adv_gain`** (`-0.0228` to `-0.1972`).
- **Why we locked the Hard-Stop:** Zero-shot flow-matching cloners like `F5-TTS` condition on coarse Mel-filterbank envelopes rather than fine within-harmonic phase. Hiding strictly under existing harmonic peaks leaves the macro Mel formant envelope intact and kills black-box transfer — whereas sampling full-band `300–3,400 Hz` sub-windows (`targeted_subwin2x4p0s`) preserved transfer across all 4 platforms.

---

### Q3. Why is Gate 4 average purifier recovery `32.9%`, why is `noisereduce` `-243.8%`, and why did single-speaker `jyot` reach `94.1%`?
- **Exact Accounting (Zero Hiding Behind Unclamped Means):**
  - Across all `N=3` speakers, raw mean Gate 4 attack recovery was **`32.9%` (`67.1%` survival, purified `STOI 0.9325`)** for `ffmpeg_afftdn` and **`23.6%` (`76.4%` survival, purified `STOI 0.9052`)** for neural `speechbrain/metricgan-plus-voicebank`.
  - Meanwhile, `noisereduce` produced **`-243.8%` raw recovery**: when baseline shield drop is modest and non-stationary spectral gating distorts clean vocal formants enough to lower `sim_purified_clone` further, dividing by a small denominator produces a large negative ratio. **That `-243.8%` is unclamped denominator leverage from speech distortion, NOT `>100%` shield survival** — so our reports compute **clamped `[0%, 100%]` recovery** and **valid-clip ratios (`n_valid / n_total`)** alongside raw means.
  - Critically, single-speaker inspection exposes worst-case vulnerability: on `jyot` (`4.75s`), **`ffmpeg_afftdn` recovered `94.1%` (`5.9%` survival)** and **`metricgan_plus` recovered `56.8%` (`43.2%` survival)**.
- **Physical Explanation & Engineering Consequence:** Adaptive Wiener-FFT filters (`afftdn=nf=-25`) estimate a stationary/short-time noise floor and can strip steady inter-formant energy on short 5s clips (adding `afftdn` directly into BPDA reached `25.0%` hard clone rejection `@ 0.5774` in our `afftdnBPDA` ablation). Because an adaptive attacker *can* recover `94.1%` on a short clip like `jyot`, our dashboard surfaces worst-case clip recovery directly on the Gate 4 KPI card (`warn` state) and pairs passive shielding with Exposure Auditing and Family Safe-Word verification.

---

### Q4. What happens against generative diffusion purifiers (`De-AntiFake`, `VocalBridge`) or unseen voice cloners?
- **Generative Diffusion / Re-Synthesis Purifiers (`De-AntiFake`, `VocalBridge`):** An adversary using a heavy speech-to-speech diffusion purifier or ASR-to-TTS bottleneck re-synthesizes speech from latent phonetic units, which can strip bounded `L_inf` waveform perturbations (often washing out fine speaker prosody too). We explicitly disclose `De-AntiFake` and `VocalBridge` as out-of-scope upper-bound threats in every report and UI banner.
- **Unseen Cloners & Strict Black-Box Isolation:** `F5TTS_v1_Base` was evaluated with **100% black-box isolation** (zero weights, zero Mel extractor code, and zero gradients shared with our `WavLM` surrogate), and we also added an isolated 2-venv Coqui `XTTS-v2` harness (`eval_cloner2_xtts.py`) so cross-architecture VQ-VAE/GPT transfer can be audited without touching `/content/vax_env` pins.

---

### Q5. How do you prove you didn't cheat on `ECAPA-TDNN` / `F5-TTS` or just degrade speech with random noise?
1. **Code-Level Architectural Air-Gap (`AGENTS.md` Rule #3 & #4):**
   - Stage A loads **only** `microsoft/wavlm-base-plus-sv`, exports final PCM16 `.wav` files to disk, and flushes GPU memory (`del surrogate`, `gc.collect()`, `torch.cuda.empty_cache()`).
   - Stage B loads `F5TTS_v1_Base` onto a clean GPU and clones solely from disk WAVs; Stage C loads `speechbrain/spkrec-ecapa-voxceleb` solely to score cosine similarity.
2. **Exact Equal-SNR Random Noise Control (`<= 0.0002 dB` Pre-Channel & Verified `6-Row` Post-WhatsApp):**
   - Every speaker clip is paired with a binary-search-calibrated (`36` iterations) speech-shaped pink `300–3,400 Hz` random noise control quantized to PCM16 within `<= 0.0002 dB` on disk.
   - Across `6 rows` (`ap`, `jyot`, `raj` `shielded` + `noise_ctrl`) forwarded through **real mobile WhatsApp (`REAL_WHATSAPP`)**, VaxMedia achieved **`mean post_wa_drop = 0.10623`**, **`75.9%` mean retention** across valid retention rows (`ap: 99.5%`, `jyot: 52.3%`, `raj: N/A` — 3 speakers tested, 2 valid retention denominators), **mean aligned STOI `0.8397` (shield) vs. `0.8656` (`noise_ctrl`)**, and beat real post-WhatsApp Equal-SNR noise controls on **`3/3` speakers (`mean net_gain = +0.08112`)**: `ap: +0.02925` (`STOI 0.8495` vs. noise `0.8803`), `jyot: +0.15053` (`STOI 0.7870` vs. noise `0.8015`), and `raj: +0.06359` (`STOI 0.8827` vs. noise `0.9150`).

---

### Q6. How were your `0.5315` and `0.5774` EER thresholds calibrated, what are the exact `@ 0.5774` hard rejection rates, and what is the status of the blind human test?
- **Dual `0.00%`-EER Gate 1 Calibrations (`0.5315` Public vs. `0.5774` In-Domain Indian):**
  - **Public Multi-Utterance Calibration (`N=10`):** Separate utterances achieved **`EER = 0.00%`**, **`ROC-AUC = 1.0000`**, **`eer_threshold = 0.5315`** (Mean Genuine **`0.8016`** vs. Mean Impostor **`0.1305`**).
  - **In-Domain Indian Voice Calibration (`gate1_indian_n3/gate1_threshold.json`, `N=3`: `heet`, `paras`, `yogendar`):** Achieved **`EER / FAR / FRR = 0.00%`**, **`ROC-AUC = 1.0000`**, **`eer_threshold = 0.5774`** (Mean Genuine **`0.8025`** vs. Mean Impostor **`0.2054`**, separation gap **`+0.5971`**).
- **Exact Hard Clone Rejection Rates (`@ 0.5774` In-Domain Indian EER Alongside `@ 0.5315` Public EER | `StaleWarnings=0`):**
  - **`social_v2` (`--eps 0.020`):** **`33.3%`** `@ 0.5774` (`@ 0.5315`: **`25.0%`**)
  - **`social_targeted`:** **`8.3%`** `@ 0.5774` (`@ 0.5315`: **`8.3%`**)
  - **`gate3_whatsapp` (`6 rows`):** **`0.0%`** `@ 0.5774` (`@ 0.5315`: **`0.0%`**)
  - **`social_yt_eval` (Real YouTube Unlisted, `N=1`):** **`100.0%`** `@ 0.5774`
  - **Controlled Ablations (`@ 0.5774`):** `afftdnBPDA` **`25.0%`** | `subwin2x4p0s` **`25.0%`** | `loudnormRMS` **`16.7%`**
  - **Why `0.0%` hard rejection on `gate3_whatsapp` despite `0.10623` mean `post_wa_drop`, `75.9%` mean retention, and `+0.08112` mean `net_gain`?** Because unprotected `F5-TTS` clones start high (`0.7222–0.8498`), post-WhatsApp shielded clones drop meaningfully below both unprotected and equal-SNR noise controls (`3/3` speakers positive) without crossing the binary `0.5774` / `0.5315` cutoff on every clip. Reporting **both** binary rejection and noise-controlled differential drop ensures zero overclaiming.
- **Realistic Fair Blind Listening Pack (`clean_demo_blind/`) & 5-Friend Poll Status:**
  - Built via `build_clean_demo_blind.py` (`nfe_step=64`, `cfg=2.0`, identical `1.0s` trailing silence padding, `<= 10.0s` pre-pad guard) producing `reference_original.wav`, `sample_A.wav`, `sample_B.wav`, and `01_original.wav` (with private answer key isolated outside the shareable folder).
  - **Initial ear check:** `sample_A` sounds noticeably less similar to the reference speaker while `sample_B` retains slight similarity.
  - **5-friend blind listening poll:** **`TBD (same-speaker pack regeneration & 5-friend poll in progress)`** (zero fabricated percentages).

---

### Q7. Why is this Phase 0 repository (`vaxmedia-lab`) frozen separately from your Jan 1 production repository (`vaxmedia-app`), and is your deployment stack ready?
- **Strict Hackathon Fresh-Code Compliance:** `vaxmedia-lab` contains **zero** web UI, FastAPI, or Dockerfile application code. It is frozen as our pre-hackathon acoustic physics, codec survival, and red-team evidence repository (`StaleWarnings=0`), ensuring 100% of `vaxmedia-app` product code is authored from scratch starting **Jan 1, 2027**.
- **Pre-Verified Jan 1 Infrastructure Readiness:**
  - **Docker Hub (`heet89`):** Verified active.
  - **Vercel (`heet89`, Hobby plan):** Verified active.
  - **Nosana (`fundforaistartup@gmail.com`):** Logged in (`$0.00` current credits, pending `$70` hackathon GPU grant).
  - **Nebius (`$25 + $25`):** Grant application in review (28 Dec 2026 confirmation email).
  - **Colab Hugging Face Secret:** Rotated to a read-only token in Colab Secrets (zero secrets or private blind keys in Git).

---

### Q8. If a creator shields a YouTube video or Instagram Reel, what happens to video frames, hard clone rejection, and real-platform speech intelligibility (STOI)?
- **Video Stream Bitstream Copy (`-c:v copy`):** `remux_protected_video` copies the original H.264/HEVC video stream untouched (`-map 0:v:0 -map 1:a:0 -c:v copy`) while encoding the shielded audio track to `-c:a aac -b:a 192k -movflags +faststart` — zero video frame re-encoding.
- **Verified Real YouTube Unlisted Upload (`social_yt_eval`, `N=1`):** Achieved **`100.0%` hard clone rejection (`@ 0.5774` in-domain Indian EER)** while speech intelligibility shifted from **`0.6944` to `0.6940` STOI** (`-0.0004` delta), confirming virtually zero additional intelligibility loss beyond YouTube's native `AAC + loudnorm` transcode.
