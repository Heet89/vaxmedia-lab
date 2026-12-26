# Phase 1 Fresh-Repo Architecture Blueprint (`vaxmedia-app` — Starts Jan 1, 2027)

> **CLEAN-ROOM COMPLIANCE NOTICE**
> This document is an **architectural specification only**. Zero production web server, FastAPI, frontend, or Dockerfile code resides in `vaxmedia-lab`. On **Jan 1, 2027**, initialize a brand-new empty repository (`vaxmedia-app`) and implement the product stack below from scratch, informed by the locked empirical findings of Phase 0.

---

## 1. Locked Phase 0 Physics Carried Into Phase 1

| Design Decision | Phase 0 Empirical Justification (Dec 26, 2026) | Phase 1 Product Default |
| :--- | :--- | :--- |
| **Default Protection Engine** | `social_shield_v2` (`--eps 0.020`) achieved `+0.1119` net gain on WhatsApp Opus 16k, `+0.1771` on Instagram AAC 96k, `+0.0902` on YouTube AAC 128k (`STOI 0.9092–0.9372`), and `99.5%` real mobile WhatsApp retention (`+0.1542` post-WA drop). | **"Standard Social Shield (v2)"** preset (`eps=0.020`, `300–3,400 Hz` mid-band + Hybrid FFmpeg BPDA). |
| **High-Consistency Mode (Long Clips >= 10s)** | `social_shield_targeted` (`--lambda_target 1.0`) achieved **`12/12` positive `net_adv_gain`** across all speakers (including 15.89s `ap`) and pushed `jyot` WhatsApp clone similarity to `0.31651` (`< 0.3201` diff-speaker baseline). | **"Targeted Decoy Mode"** preset bundled with 3 built-in anonymized reference decoy embeddings (male/female/neutral pitch anchors) so single-file uploads never need a multi-file directory. |
| **Excluded Method (`v3` Hard-Stop)** | STFT harmonic-peak masking (`v3`) yielded `11/12` (`eps=0.020`) and `12/12` (`eps=0.045`) negative `net_adv_gain` rows despite `0.95–0.99` STOI. | **Do NOT ship STFT harmonic-peak masking** as a protection mode; feature only as an educational ablation slide/card. |
| **Creator Video Pipeline** | `-map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 192k` preserved 100% original video bitstream quality. | Native `.mp4` / `.mov` Reel & Short upload -> lossless video remux download. |
| **Sequential 15 GB GPU Memory Lifecycle** | Running `WavLM`, `F5-TTS`, and `ECAPA-TDNN` sequentially with explicit `gc.collect()` + `torch.cuda.empty_cache()` prevented OOM on 15 GB GPUs. | Strict stage-isolated worker queue (`protect` job unloads `WavLM` before optional `redteam-audit` job loads `F5-TTS` -> `ECAPA-TDNN`). |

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
│   └── job_definition.json       # Nosana decentralized GPU container deployment spec
├── backend/
│   ├── app/
│   │   ├── main.py               # FastAPI entrypoint & CORS / static mount
│   │   ├── config.py             # Env settings, max upload duration (30s), temp TTL cleanup
│   │   ├── models.py             # Pydantic request/response schemas
│   │   ├── worker.py             # Sequential GPU task runner with explicit VRAM teardown
│   │   ├── shield_engine.py      # Clean-room implementation of Mid-Band BPDA + Targeted Decoy
│   │   ├── video_remux.py        # FFmpeg audio extract + lossless `-c:v copy` MP4 remuxer
│   │   └── redteam_audit.py      # Optional live held-out F5-TTS + ECAPA-TDNN Exposure Audit
│   ├── anchors/                  # 3 pre-computed, consented decoy WavLM speaker vectors (.npy)
│   └── tests/
│       └── test_api_dryrun.py    # Fast CPU endpoint & FFmpeg remux tests
└── frontend/
    ├── index.html                # Zero-bloat Creator Studio & Red-Team Audit UI
    ├── styles.css
    └── app.js
```

---

## 3. Two-Tab Creator & Judge UX Specification

### Tab 1: Protect Voice Note / MP4 Reel (Creator Firewall)
1. **Drag-and-Drop Media Input:** Accepts `.wav`, `.ogg`, `.m4a`, `.mp3`, `.mp4`, or `.mov` (up to 30 seconds for fast live demo turnaround).
2. **Defense Mode Selector:**
   - `Targeted Decoy Push (Recommended — 12/12 Multi-Platform Consistency)`: Selects distant pre-computed vocal-tract decoy anchor automatically by opposite centroid distance.
   - `Standard Mid-Band Shield (v2 Baseline — 99.5% WhatsApp Retention)`.
3. **Platform Codec BPDA Profile:**
   - `All Social (WhatsApp Opus 16k + Instagram AAC 96k + YouTube AAC 128k)` *(default)*
   - `WhatsApp Voice Note (libopus 16k VoIP)`
   - `Instagram Reel (AAC 96k + -14 LUFS loudnorm)`
   - `YouTube Short / Video (AAC 128k + -14 LUFS loudnorm)`
4. **Instant Output Card:**
   - Side-by-side Original vs. Protected waveform/audio player (or inline `<video>` preview for `.mp4` Reels).
   - Real-time measured **Clean SNR (dB)**, **Aligned STOI**, and **Codec Framing Lag (`ms`)**.
   - One-click download (`<name>_protected.wav` or lossless `<name>_protected.mp4`).

### Tab 2: Live Red-Team Exposure Audit & Judge Showcase
1. **Pre-Loaded Verified Showcase Mode (Instant, Zero GPU Wait):**
   - Renders the verified `jyot` 6-track A/B comparison (`0.7222` unprotected clone -> `0.5300` shielded clone -> `0.4561` real-WhatsApp clone; `0.3165` Targeted WhatsApp clone) so judges can audition results instantaneously even before running a live GPU job.
2. **Live "Attack My Voice" Red-Team Audit Button (Optional GPU Trigger):**
   - Runs sequential held-out `F5-TTS` Hindi/Hinglish synthesis on both the user's Original and Protected audio, then scores both clones with held-out `ECAPA-TDNN` against the original voice.
   - Displays **Before vs. After Clone Similarity Meter** + **Equal-SNR Noise Control Margin (`net_adv_gain`)** + **Family Safe-Word Protocol Card** (for protecting users whose older unprotected clips are already public).

---

## 4. FastAPI Endpoint Contracts

### `POST /api/protect`
- **Content-Type:** `multipart/form-data`
- **Form Fields:**
  - `file`: uploaded audio/video binary
  - `mode`: `"targeted"` (default) | `"standard_v2"`
  - `profile`: `"all_social"` (default) | `"whatsapp"` | `"instagram"` | `"youtube"`
  - `eps`: `float` (default `0.020`, clamped to `[0.010, 0.030]`)
  - `steps`: `int` (default `40` for interactive demo speed, `60` for max strength)
  - `run_redteam_audit`: `bool` (default `false` for fast `<15s` shield return; `true` queues Stage B `F5-TTS` + Stage C `ECAPA-TDNN`)
- **Response (`202 Accepted`):**
  ```json
  {
    "job_id": "9f8c2b1e4a",
    "status": "queued",
    "poll_url": "/api/status/9f8c2b1e4a"
  }
  ```

### `GET /api/status/{job_id}`
- **Response (`200 OK`):**
  ```json
  {
    "job_id": "9f8c2b1e4a",
    "status": "completed",
    "stage": "done",
    "is_video": true,
    "mode": "targeted",
    "profile": "instagram",
    "metrics": {
      "snr_db": 24.18,
      "stoi": 0.9184,
      "target_decoy_id": "anchor_low_m1",
      "gen_sec": 11.4,
      "ecapa_sim_orig_clone": 0.758,
      "ecapa_sim_shield_clone": 0.442,
      "ecapa_drop": 0.316
    },
    "downloads": {
      "protected_media_url": "/api/download/9f8c2b1e4a/protected.mp4",
      "orig_clone_url": "/api/download/9f8c2b1e4a/clone_orig.wav",
      "shield_clone_url": "/api/download/9f8c2b1e4a/clone_shield.wav"
    },
    "honest_disclosures": [
      "Protects newly shared uploads only; pair with Family Safe-Word for prior public audio.",
      "Tested against Opus/AAC compression, ffmpeg_afftdn, noisereduce, and MetricGAN+; diffusion purifiers remain an active research boundary."
    ]
  }
  ```

### `GET /api/demo-metrics`
- Returns locked benchmark summary JSON (verified multi-platform `v2`, `Targeted`, `Gate 3` Real WhatsApp, and `Gate 4` purifier survival curves) to populate Tab 2 charts offline.

---

## 5. Pinned Container & Nosana GPU Deployment Notes

- **Base Image & Pin Invariants (Proven in Phase 0 `/content/vax_env`):**
  - Base: `nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04`
  - System packages: `python3.10`, `ffmpeg` (with `libopus` + `aac` + `loudnorm` + `afftdn`), `libsndfile1`
  - Pinned Python core (install via `uv` to prevent dependency drift):
    - `numpy==1.26.4`
    - `torch==2.6.0`
    - `torchaudio==2.6.0`
    - `transformers==4.49.0`
    - `f5-tts==1.2.0`
    - `speechbrain` (loaded with `LocalStrategy.COPY`)
    - `pystoi` (`--no-deps`), `fastapi`, `uvicorn[standard]`, `python-multipart`
  - Container environment variables: `MPLBACKEND=Agg`, `HF_HOME=/app/.cache/huggingface` (pre-warm `microsoft/wavlm-base-plus-sv` during image build so cold-start latency is `<3s`).
- **Nosana Job Template (`nosana/job_definition.json`):**
  - Minimum GPU tier: **NVIDIA T4 / RTX 3060 / RTX 4090 (>= 12–15 GB VRAM)**, single-concurrency worker lock (`asyncio.Lock()`) enforcing sequential Stage A -> Stage B -> Stage C VRAM teardown.
  - Expose port `8000` for FastAPI + static SPA frontend.

---

## 6. Day 1 – Day 3 Fresh-Repo Execution Schedule

- **Day 1 (Jan 1 — Core Engine & API):**
  - Initialize fresh `vaxmedia-app` repo; build `Dockerfile.gpu` with pinned `torch 2.6.0` + `numpy 1.26.4` + `ffmpeg`.
  - Implement clean-room `shield_engine.py` (`Standard v2` + `Targeted Decoy` with 3 consented anchor embeddings), `video_remux.py` (`-c:v copy`), and `/api/protect` + `/api/status/{job_id}`.
- **Day 2 (Jan 2 — 2-Tab Creator UI & Live Red-Team Audit):**
  - Build dark-mode 2-Tab frontend (`Protect Audio / MP4 Reel` + `Live Red-Team Audit & Showcase`).
  - Wire sequential `redteam_audit.py` (`F5-TTS` -> teardown -> `ECAPA-TDNN` -> teardown) and automatic temp-file cleanup.
- **Day 3 (Jan 3 — Nosana GPU Deployment, N>=10 Expansion & Demo Video):**
  - Deploy container to Nosana GPU node, record 2-minute live choreography (`docs/PITCH_DECK.md`), run expanded `N >= 10` multi-utterance Gate 1 + post-WhatsApp `noise_ctrl` confirmation, and finalize submission.
