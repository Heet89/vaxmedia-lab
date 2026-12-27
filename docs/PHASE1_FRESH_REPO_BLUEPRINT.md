# Phase 1 Fresh-Repo Architecture Blueprint (`vaxmedia-app` — Starts Jan 1, 2027)

> **CLEAN-ROOM COMPLIANCE & ZERO-HYPE NOTICE**
> This document is an **architectural specification only**. Zero production web server, FastAPI, frontend, or Dockerfile code resides in `vaxmedia-lab`. On **Jan 1, 2027**, initialize a brand-new empty repository (`vaxmedia-app`) and implement the product stack below from scratch. Every optimization in Phase 1 is governed by the **Strict 1-Change-at-a-Time Verification Protocol** (Section 6) — zero unmeasured speed, quality, or purifier-immunity claims are permitted.

---

## 1. Locked Phase 0 Physics Carried Into Phase 1

| Design Decision | Phase 0 Empirical Basis (Dec 26, 2026) | Phase 1 MVP Default |
| :--- | :--- | :--- |
| **Baseline Protection Engine** | `social_shield_v2` (`--eps 0.020`) achieved `+0.1119` net gain on WhatsApp Opus 16k, `+0.1771` on Instagram AAC 96k, `+0.0902` on YouTube AAC 128k (`STOI 0.9092–0.9372`), and `99.5%` real mobile WhatsApp drop retention (`+0.1542` post-WA drop; mild hiss at `0.020`). | **"Standard Social Shield (v2)"** preset (`eps=0.020`, `300–3,400 Hz` mid-band + Hybrid FFmpeg BPDA). |
| **High-Consistency Mode** | `social_shield_targeted` (`--lambda_target 1.0`) achieved **`12/12` positive `net_adv_gain`** across all 3 speakers (including `15.89s` `ap`) and pushed `jyot` WhatsApp clone similarity to `0.31651` (`< 0.3201` diff-speaker baseline). | **"Targeted Decoy Mode"** preset bundled with 3 consented reference decoy embeddings (`.npy` anchors) so single-file uploads work without multi-file directories. |
| **Excluded Method (`v3` Hard-Stop)** | STFT harmonic-peak masking (`v3`) yielded `11/12` (`eps=0.020`) and `12/12` (`eps=0.045`) negative `net_adv_gain` rows despite `0.95–0.99` STOI. | **Do NOT ship STFT harmonic-peak masking** as a defense preset; document solely as a negative ablation. |
| **Creator Video Remuxer** | `-map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 192k` copies original video frames untouched (`--dry_run` verified in Phase 0). | Server-side FFmpeg `.mp4` / `.mov` remuxer, paired with real Instagram/YouTube upload-download cascaded-AAC verification. |
| **Single GPU Backend Target** | Hugging Face ZeroGPU is Gradio-only (`@spaces.GPU`) and incompatible with standalone FastAPI Docker workers. | **Single clean GPU deployment target: FastAPI + Docker container on Nosana GPU** (`>= 12–15 GB VRAM`). |

---

## 2. Target Fresh-Repo Directory Layout (`vaxmedia-app`)

```text
vaxmedia-app/                     # Initialize fresh git repo on/after Jan 1, 2027
├── README.md
├── LICENSE
├── docker/
│   ├── Dockerfile.gpu            # CUDA 12.4 + Python 3.10 + ffmpeg + pinned torch 2.6.0 / numpy 1.26.4
│   └── docker-compose.yml        # Local GPU / CPU dry-run stack
├── nosana/
│   └── job_definition.json       # Single GPU deployment target: Nosana container job spec
├── backend/
│   ├── app/
│   │   ├── main.py               # FastAPI entrypoint & static SPA mount
│   │   ├── config.py             # Env settings, max upload duration (30s), temp TTL cleanup
│   │   ├── models.py             # Pydantic request/response schemas
│   │   ├── worker.py             # GPU worker queue enforcing sequential VRAM lifecycle
│   │   ├── shield_engine.py      # Clean-room Mid-Band BPDA + Targeted Decoy engine
│   │   ├── video_remux.py        # FFmpeg audio extract + `-c:v copy` MP4 remuxer
│   │   └── redteam_audit.py      # Optional held-out F5-TTS + ECAPA-TDNN Exposure Audit
│   ├── anchors/                  # 3 pre-computed, consented decoy WavLM speaker vectors (.npy)
│   └── tests/
│       └── test_api_dryrun.py    # CPU endpoint & FFmpeg remux tests
└── frontend/
    ├── index.html                # 2-Tab Creator Studio & Red-Team Audit UI
    ├── styles.css
    └── app.js
```

---

## 3. Two-Tab Creator & Judge UX Specification

### Tab 1: Protect Voice Note / MP4 Reel (Creator Firewall)
1. **Media Upload:** Accepts `.wav`, `.ogg`, `.m4a`, `.mp3`, `.mp4`, or `.mov` (capped at 30 seconds in MVP so live GPU jobs finish predictably).
2. **Defense Mode Selector:**
   - `Targeted Decoy Push (12/12 Multi-Platform Positive in Phase 0)` *(default)*
   - `Standard Mid-Band Shield (v2 Baseline — 99.5% Real WhatsApp Drop Retention)`
3. **Platform Codec BPDA Profile:**
   - `All Social (WhatsApp Opus 16k + Instagram AAC 96k + YouTube AAC 128k)` *(default)*
   - `WhatsApp Voice Note (libopus 16k VoIP)`
   - `Instagram Reel (AAC 96k + -14 LUFS loudnorm)`
   - `YouTube Short / Video (AAC 128k + -14 LUFS loudnorm)`
4. **Output & Honest Telemetry Card:**
   - Side-by-side Original vs. Protected audio/video player.
   - Exact measured **Wall-Clock Generation Time (`s`)**, **Clean SNR (`dB`)**, **Aligned STOI**, and **Codec Framing Lag (`ms`)**.
   - Transparent acoustic note disclosing mild `--eps 0.020` background hiss trade-off and non-retroactivity on prior public uploads.

### Tab 2: Live Red-Team Exposure Audit & Judge Showcase
1. **Pre-Loaded Verified Showcase Mode (Zero Queue Wait):**
   - Renders the locked Phase 0 `jyot` 6-track A/B comparison (`0.7222` unprotected clone -> `0.5300` `v2` shielded clone -> `0.4561` real-WhatsApp clone; `0.3165` Targeted WhatsApp clone vs. `0.3201` diff-speaker mean) alongside worst-case Gate 4 denoiser disclosures (`jyot` `94.1%` `ffmpeg_afftdn` recovery).
2. **Optional Live "Attack My Voice" Red-Team Audit (Explicit GPU Queue Trigger):**
   - Runs held-out `F5TTS_v1_Base` (Indian-accented English benchmark text) on Original and Protected audio, then scores both clones with held-out `ECAPA-TDNN`.
   - Displays **Before vs. After ECAPA Similarity**, **Calibrated Gate 1 EER Clone Rejection Status** (once multi-utterance `_ref` + `_real` EER is calibrated), and a **Family Safe-Word Protocol Card** for defense-in-depth against adaptive denoisers and historical public recordings.

---

## 4. FastAPI Endpoint Contracts

### `POST /api/protect`
- **Content-Type:** `multipart/form-data`
- **Form Fields:**
  - `file`: uploaded audio/video binary
  - `mode`: `"targeted"` (default) | `"standard_v2"`
  - `profile`: `"all_social"` (default) | `"whatsapp"` | `"instagram"` | `"youtube"`
  - `eps`: `float` (default `0.020`, clamped to `[0.010, 0.030]`)
  - `steps`: `int` (default `60`; lower step presets exposed only if validated via Section 6 A/B protocol)
  - `run_redteam_audit`: `bool` (default `false`; when `true`, queues sequential Stage B `F5-TTS` + Stage C `ECAPA-TDNN`)
- **Response (`202 Accepted`):**
  ```json
  {
    "job_id": "9f8c2b1e4a",
    "status": "queued",
    "poll_url": "/api/status/9f8c2b1e4a"
  }
  ```

### `GET /api/status/{job_id}`
- **Response (`200 OK` — schema contract; numeric fields populated strictly at runtime):**
  ```json
  {
    "job_id": "9f8c2b1e4a",
    "status": "completed",
    "stage": "done",
    "is_video": true,
    "mode": "targeted",
    "profile": "instagram",
    "metrics": {
      "wall_clock_sec": null,
      "snr_db": null,
      "stoi": null,
      "target_decoy_id": "anchor_01",
      "ecapa_sim_orig_clone": null,
      "ecapa_sim_shield_clone": null,
      "ecapa_drop": null,
      "clone_rejected_at_eer": null
    },
    "downloads": {
      "protected_media_url": "/api/download/9f8c2b1e4a/protected.mp4",
      "orig_clone_url": null,
      "shield_clone_url": null
    },
    "honest_disclosures": [
      "Protects newly shared uploads only; pair with Family Safe-Word for prior public audio.",
      "Phase 0 Gate 4 showed 67.1%-76.4% N=3 mean survival but up to 94.1% single-clip recovery under ffmpeg_afftdn; passive shields are not standalone immunity against adaptive purifiers."
    ]
  }
  ```

### `GET /api/demo-metrics`
- Returns locked Phase 0 benchmark JSON (`v2`, `Targeted`, `v3` Hard-Stop, `Gate 3` Real WhatsApp, and `Gate 4` raw/clamped/worst-case purifier stats) for Tab 2 charts.

---

## 5. Pinned Container & Single-Backend Nosana GPU Deployment

- **Deployment Scope:** Deploy **one** clean containerized backend (**FastAPI + Docker on Nosana GPU**). Do **not** split engineering effort across Hugging Face ZeroGPU (Gradio-only) or secondary hosting stacks during the Jan 1–4 sprint.
- **Pinned Environment (Matching Validated `/content/vax_env`):**
  - Base image: `nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04`
  - System packages: `python3.10`, `ffmpeg` (`libopus`, `aac`, `loudnorm`, `afftdn`), `libsndfile1`
  - Pinned Python packages (`uv` install): `numpy==1.26.4`, `torch==2.6.0`, `torchaudio==2.6.0`, `transformers==4.49.0`, `f5-tts==1.2.0`, `speechbrain` (`LocalStrategy.COPY`), `pystoi` (`--no-deps`), `fastapi`, `uvicorn[standard]`, `python-multipart`
  - Env guards: `MPLBACKEND=Agg`, pre-cached `microsoft/wavlm-base-plus-sv` weights inside image.

---

## 6. Strict 1-Change-at-a-Time Verification Protocol & Schedule

Every Phase 1 engineering change to the shield or runtime MUST be benchmarked **one change at a time** against the locked `social_shield_v2` / `social_shield_targeted` baseline, logging exact **Wall-Clock Time (`s`)**, **Held-Out ECAPA Similarity**, **Clone Rejection Rate (`%` at Gate 1 EER)**, and **Aligned STOI** before and after each individual step (reverting any step that regresses protection or STOI):

1. **Step A (Pure Systems I/O — Zero Math Change):**
   - Keep `WavLMForXVector` resident in VRAM for `/api/protect` requests (unloading only when an explicit `run_redteam_audit=true` job needs `F5-TTS` / `ECAPA-TDNN` on a 15 GB GPU) and eliminate redundant temporary disk file writes via piped FFmpeg stdio. Verify bit-identical/statistically equivalent ECAPA & STOI and log exact wall-clock delta.
2. **Step B (Controlled DSP Bug-Fix A/B Tests — One Fix Per Run):**
   - *Test B1:* Rescale `loudnorm` BPDA decoded audio back to pre-codec RMS before Straight-Through Estimator residual `(x_codec_aligned - x).detach()`. Log Wall-Clock, ECAPA, Clone Rejection Rate, and STOI vs. Step A.
   - *Test B2:* Replace unsigned `np.abs(xcorr)` with signed `xcorr` peak selection in `align_signals_xcorr`. Log all 4 metrics vs. Test B1.
3. **Step C (Controlled Latency / Precision A/B Tests — Only After Step B Locks):**
   - Test FP16 surrogate forward/backward and/or reduced PGD step counts (`60 -> 40 -> 25` steps) one parameter at a time. Expose a `"Fast Preview"` preset in the UI **only** if its measured post-codec ECAPA drop and STOI pass against Equal-SNR noise controls.
4. **Day 1–3 Sprint Milestones:**
   - **Day 1 (Jan 1):** Initialize `vaxmedia-app`, build `Dockerfile.gpu`, implement baseline `shield_engine.py` + `video_remux.py` + FastAPI endpoints, and execute **Step A** measurement.
   - **Day 2 (Jan 2):** Execute **Step B & Step C** controlled A/B logs, build 2-Tab Creator Studio UI, and verify real Instagram/YouTube `.mp4` upload-download cascaded-AAC survival.
   - **Day 3 (Jan 3):** Deploy Docker image on Nosana GPU node, complete `N >= 10` multi-utterance (`_ref` + `_real`) Gate 1 EER + blind listening check, and record the 2-minute demo video.

---

## 7. Post-MVP / Deferred R&D (Explicitly Excluded From Jan 1–4 MVP)

To prevent scope creep and unverified engineering failures during the hackathon window, the following ideas are **strictly deferred to Post-MVP R&D**:

- **Client-Side `ffmpeg.wasm` Browser Video Remuxing (Deferred):** Running WebAssembly FFmpeg inside mobile/desktop browsers hits `2–4 GB` WASM heap limits on high-bitrate `.mp4` Reels, requires strict `Cross-Origin-Embedder-Policy` / `SharedArrayBuffer` headers that break standard embeds, and adds multi-megabyte WASM bundle latency. Keep `.mp4` `-c:v copy` remuxing server-side in native `ffmpeg`.
- **Non-Additive Formant / Pitch Warping (Deferred):** Time-scale or LPC/McAdams formant warping alters speaker prosody and fundamental pitch non-linearly, carrying a high risk of audible robotic or gender-shifted artifacts unacceptable to social creators without extensive human MOS listening trials.
