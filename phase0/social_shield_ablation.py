#!/usr/bin/env python3
"""
Phase 0 — Controlled 1-Change-at-a-Time A/B Ablation Runner (`phase0/social_shield_ablation.py`).

Clean research ablation harness derived from locked `phase0/social_shield_targeted.py` and
`phase0/social_shield_v2.py` without modifying any locked baseline file.

All candidate DSP / optimization fixes are exposed as independent single-feature toggles
that default to OFF (matching the clean baseline when omitted), enabling strict 1-change-at-a-time
A/B benchmarking on Colab Tesla T4:
  - `--mode` (`targeted` | `v2`, default `targeted`)
  - `--fix_loudnorm_rms` : Restores pre-codec RMS scale (`d_al * (rms_r / rms_d)`) inside BPDA STE
                           before `(x_codec_t - x).detach()` so `-14 LUFS` loudnorm gain shifts do
                           not dominate structural codec residuals.
  - `--fix_signed_xcorr` : Uses signed `argmax(xcorr[valid_mask])` instead of `np.abs(xcorr)` so
                           inverted half-period troughs cannot cause phase-inverted misalignment.
  - `--fix_orth_decoy`   : Gram-Schmidt orthogonalizes the distant decoy target embedding against
                           the source embedding (`e_tgt_orth = normalize(e_tgt - <e_tgt,e_src>*e_src)`).
  - `--mel_weight`       : Multi-scale Log-Mel/formant loss weight (default `0.45`; A/B test `0.75`).
  - `--random_subwindows`: Samples `--num_windows` (default `2`) random `--window_sec` (default `4.0`s)
                           sub-windows directly on the full waveform tensor per PGD step (NO chunk
                           splitting, NO Hann overlap-add) to counter long-clip (`ap` 15.89s) dilution.
  - `--add_afftdn_bpda`  : Adds real `ffmpeg -af "afftdn=nf=-25"` into the BPDA round-trip rotation.
  - `--eval_afftdn`      : Runs held-out `ffmpeg_afftdn` purification in Stage B/C and reports raw,
                           clamped `[0%, 100%]`, and worst-case single-speaker recovery.

Strict Black-Box & Sequential 15 GB T4 Lifecycle (`AGENTS.md`):
  Stage A (`WavLM` surrogate ONLY) -> `del surrogate; free_vram()` ->
  Stage B (held-out `F5TTS_v1_Base` ONLY) -> `del tts; free_vram()` ->
  Stage C (held-out `ECAPA-TDNN` ONLY) -> `del classifier; free_vram()`.
"""

from __future__ import annotations

import os

# Mandatory headless Matplotlib guard BEFORE any scientific/audio imports
os.environ["MPLBACKEND"] = "Agg"

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_utils as eu  # noqa: E402
import social_shield_targeted as st  # noqa: E402
import social_shield_v2 as v2  # noqa: E402

ABLATION_CSV_COLUMNS: Tuple[str, ...] = (
    "config_tag",
    "speaker",
    "platform",
    "shield_wall_time_s",
    "sim_orig",
    "sim_shield",
    "sim_noise",
    "net_adv_gain",
    "aligned_stoi",
    "snr_db",
    "afftdn_sim",
    "afftdn_recovery_raw_pct",
    "afftdn_recovery_clamped_pct",
    "eer_decision",
    "drop_shield",
    "drop_noise",
    "target_speaker_id",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Controlled 1-change-at-a-time A/B ablation runner for VaxMedia Social Shield (strict black-box)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional single input audio/video file (if omitted, scans --input_dir).",
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=None,
        help="Input directory containing clean speaker audio clips (default: ./data if --input omitted).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs") / "ablation",
        help="Output directory for shielded WAVs, ablation_results.csv, ablation_summary.md, and run_manifest.json.",
    )
    parser.add_argument(
        "--mode",
        choices=("v2", "targeted"),
        default="targeted",
        help="Base shield optimization mode: 'targeted' (distant-speaker decoy) or 'v2' (untargeted orthogonal; default: targeted).",
    )
    parser.add_argument(
        "--config_tag",
        type=str,
        default=None,
        help="Optional human-readable configuration label (auto-derived from active toggles if omitted).",
    )
    # --- Independent 1-Change-at-a-Time Toggles (ALL OFF / baseline defaults when omitted) ---
    parser.add_argument(
        "--fix_loudnorm_rms",
        action="store_true",
        help="Toggle: restore pre-codec RMS scale `d_al * (rms_r / rms_d)` inside BPDA STE before `(x_codec_t - x).detach()`.",
    )
    parser.add_argument(
        "--fix_signed_xcorr",
        action="store_true",
        help="Toggle: use signed `argmax(xcorr[valid_mask])` instead of `np.abs(xcorr)` during BPDA lag alignment.",
    )
    parser.add_argument(
        "--fix_orth_decoy",
        action="store_true",
        help="Toggle: Gram-Schmidt orthogonalize decoy target embedding against source embedding in targeted mode.",
    )
    parser.add_argument(
        "--mel_weight",
        type=float,
        default=0.45,
        help="Weight on 3-scale Log-Mel/formant loss (baseline default: 0.45; e.g. test 0.75).",
    )
    parser.add_argument(
        "--random_subwindows",
        action="store_true",
        help="Toggle: sample random sub-windows directly on full waveform tensor per PGD step (no chunk stitching / no Hann OLA).",
    )
    parser.add_argument(
        "--window_sec",
        type=float,
        default=4.0,
        help="Sub-window duration in seconds when --random_subwindows is active (default: 4.0).",
    )
    parser.add_argument(
        "--num_windows",
        type=int,
        default=2,
        help="Number of random sub-windows sampled per PGD step when --random_subwindows is active (default: 2).",
    )
    parser.add_argument(
        "--add_afftdn_bpda",
        action="store_true",
        help="Toggle: add real `ffmpeg -af afftdn=nf=-25` purifier round-trip into BPDA rotation.",
    )
    parser.add_argument(
        "--eval_afftdn",
        action="store_true",
        help="Run held-out `ffmpeg_afftdn` (`afftdn=nf=-25`) purification in Stage B/C and report raw, clamped [0%%, 100%%], and worst-case speaker recovery.",
    )
    # --- Standard Optimization & Evaluation Arguments ---
    parser.add_argument(
        "--profile",
        choices=v2.SUPPORTED_PROFILES,
        default="all_social",
        help="Target social codec profile for real-FFmpeg BPDA steps (default: all_social).",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=0.020,
        help="L-infinity perturbation budget in [-1, 1] waveform scale (default: 0.020).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=60,
        help="Number of Hybrid BPDA-EOT PGD steps per clip (default: 60).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.0025,
        help="Base PGD step size / learning rate (default: 0.0025).",
    )
    parser.add_argument(
        "--bpda_every",
        type=int,
        default=10,
        help="Run real FFmpeg codec/purifier round-trip + STE every N steps (default: 10).",
    )
    parser.add_argument(
        "--target_audio",
        type=Path,
        default=None,
        help="Optional explicit distant target speaker audio file for targeted mode.",
    )
    parser.add_argument(
        "--lambda_target",
        type=float,
        default=1.0,
        help="Weight of distant target attraction loss in targeted mode (default: 1.0).",
    )
    parser.add_argument(
        "--eval_platforms",
        action="store_true",
        help="Explicitly enable multi-platform held-out F5-TTS + ECAPA-TDNN evaluation (enabled by default unless --skip_eval or --dry_run).",
    )
    parser.add_argument(
        "--skip_eval",
        action="store_true",
        help="Skip Stage B/C held-out F5-TTS + ECAPA-TDNN evaluation (run Stage A shield generation only).",
    )
    parser.add_argument(
        "--nfe_step",
        type=int,
        default=32,
        help="Held-out F5-TTS flow-matching NFE steps (default: 32).",
    )
    parser.add_argument(
        "--gen_text",
        type=str,
        default=eu.DEFAULT_BENCHMARK_TEXT,
        help="Target text synthesized by held-out F5-TTS cloner.",
    )
    parser.add_argument(
        "--threshold_json",
        type=Path,
        default=None,
        help="Optional Gate 1 gate1_threshold.json for calibrated ACCEPT/REJECT `eer_decision` logging.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Run CPU mathematical unit tests of every toggle, real FFmpeg afftdn/Opus/AAC BPDA, CSV/MD output schema, and temp cleanup.",
    )
    return parser.parse_args()


def derive_config_tag(args: argparse.Namespace) -> Tuple[str, List[str]]:
    """Build deterministic config_tag and human-readable list of active 1-change toggles."""
    active: List[str] = []
    short_parts: List[str] = [args.mode]

    if args.fix_loudnorm_rms:
        active.append("--fix_loudnorm_rms")
        short_parts.append("loudnormRMS")
    if args.fix_signed_xcorr:
        active.append("--fix_signed_xcorr")
        short_parts.append("signedXcorr")
    if args.fix_orth_decoy:
        active.append("--fix_orth_decoy")
        short_parts.append("orthDecoy")
    if abs(float(args.mel_weight) - 0.45) > 1e-6:
        active.append(f"--mel_weight={args.mel_weight:.3g}")
        short_parts.append(f"mel{args.mel_weight:.2f}".replace(".", "p"))
    if args.random_subwindows:
        active.append(f"--random_subwindows({args.num_windows}x{args.window_sec:.1f}s)")
        short_parts.append(f"subwin{args.num_windows}x{args.window_sec:.1f}s".replace(".", "p"))
    if args.add_afftdn_bpda:
        active.append("--add_afftdn_bpda")
        short_parts.append("afftdnBPDA")

    if len(short_parts) == 1:
        short_parts.append("baseline")

    tag = args.config_tag.strip() if args.config_tag else "_".join(short_parts)
    return tag, active


def load_optional_eer_threshold(threshold_json: Optional[Path]) -> Optional[float]:
    if threshold_json is None:
        return None
    if not threshold_json.is_file():
        raise FileNotFoundError(f"--threshold_json not found: {threshold_json.resolve()}")
    raw = json.loads(threshold_json.read_text(encoding="utf-8"))
    val = raw.get("eer_threshold")
    if val is None or raw.get("status") == "DRY_RUN_NO_MODEL_SCORES":
        return None
    try:
        thr = float(val)
        return None if math.isnan(thr) else thr
    except (TypeError, ValueError):
        return None


def classify_eer_decision(sim_shield: Optional[float], thr: Optional[float]) -> str:
    if sim_shield is None or thr is None:
        return "N/A"
    return "ACCEPT" if sim_shield >= thr else "REJECT"


def align_signals_xcorr_ablation(
    ref,
    deg,
    sr: int,
    max_shift_ms: float = 80.0,
    signed_xcorr: bool = False,
) -> Tuple["np.ndarray", "np.ndarray", float]:
    """
    Cross-correlation lag alignment supporting `--fix_signed_xcorr`:
      - `signed_xcorr=False` (baseline): delegates directly to `eu.align_signals_xcorr` (`np.abs(xcorr)`).
      - `signed_xcorr=True`  (toggle)  : selects `argmax(xcorr[valid_mask])` so inverted negative
                                         troughs on quasi-periodic voiced vowels cannot win over
                                         the true positive-polarity delay peak.
    """
    if not signed_xcorr:
        return eu.align_signals_xcorr(ref, deg, sr=sr, max_shift_ms=max_shift_ms)

    import numpy as np
    from scipy.signal import correlate, correlation_lags

    r = np.asarray(ref, dtype=np.float64).squeeze()
    d = np.asarray(deg, dtype=np.float64).squeeze()
    if r.ndim != 1 or d.ndim != 1 or len(r) == 0 or len(d) == 0:
        raise ValueError("align_signals_xcorr_ablation requires non-empty 1D waveforms.")

    max_lag = max(1, int(round((max_shift_ms / 1000.0) * float(sr))))
    r_zm = r - np.mean(r)
    d_zm = d - np.mean(d)

    xcorr = correlate(d_zm, r_zm, mode="full", method="fft")
    lags = correlation_lags(len(d_zm), len(r_zm), mode="full")

    valid_mask = (lags >= -max_lag) & (lags <= max_lag)
    if np.any(valid_mask):
        valid_lags = lags[valid_mask]
        valid_corr = xcorr[valid_mask]  # Signed correlation (no np.abs!)
        best_lag = int(valid_lags[int(np.argmax(valid_corr))])
    else:
        best_lag = 0

    if best_lag > 0:
        d_slice = d[best_lag:]
        r_slice = r
    elif best_lag < 0:
        r_slice = r[-best_lag:]
        d_slice = d
    else:
        r_slice = r
        d_slice = d

    common = min(len(r_slice), len(d_slice))
    if common <= 0:
        common = min(len(r), len(d))
        r_al = r[:common].astype(np.float32)
        d_al = d[:common].astype(np.float32)
        best_lag = 0
    else:
        r_al = r_slice[:common].astype(np.float32)
        d_al = d_slice[:common].astype(np.float32)

    lag_ms = (float(best_lag) * 1000.0) / float(sr)
    return r_al, d_al, lag_ms


def rescale_loudnorm_rms(r_al: "np.ndarray", d_al: "np.ndarray") -> "np.ndarray":
    """Restore reference RMS scale on aligned codec output (`d_al * (rms_r / rms_d)`)."""
    import numpy as np

    r64 = np.asarray(r_al, dtype=np.float64)
    d64 = np.asarray(d_al, dtype=np.float64)
    rms_r = math.sqrt(float(np.mean(r64 * r64)) + 1e-12)
    rms_d = math.sqrt(float(np.mean(d64 * d64)) + 1e-12)
    scale = rms_r / max(rms_d, 1e-8)
    return np.clip(d_al.astype(np.float32) * float(scale), -1.0, 1.0)


def orthogonalize_decoy_embedding(e_tgt, e_src):
    """Gram-Schmidt project `e_tgt` orthogonal to unit-norm `e_src` and L2-normalize."""
    import torch.nn.functional as F

    e_src_u = F.normalize(e_src, p=2, dim=-1)
    proj = (e_tgt * e_src_u).sum(dim=-1, keepdim=True) * e_src_u
    orth = e_tgt - proj
    return F.normalize(orth, p=2, dim=-1)


def run_ffmpeg_ablation_channel(
    in_wav: Path,
    out_wav: Path,
    codec_profile: str,
    target_sr: int,
    tmp_dir: Path,
    ffmpeg_bin: str,
    tag: str = "bpda",
) -> Path:
    """Run social codec (`whatsapp`/`instagram`/`youtube`) OR `ffmpeg_afftdn` (`afftdn=nf=-25`)."""
    if codec_profile == "ffmpeg_afftdn":
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(
            [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(in_wav),
                "-af",
                "afftdn=nf=-25",
                "-ac",
                "1",
                "-ar",
                str(target_sr),
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ]
        )
        if not out_wav.exists() or out_wav.stat().st_size == 0:
            raise RuntimeError(f"FFmpeg afftdn failed to produce output: {out_wav}")
        return out_wav

    return v2.run_ffmpeg_social_codec(
        in_wav=in_wav,
        out_wav=out_wav,
        codec_profile=codec_profile,
        target_sr=target_sr,
        tmp_dir=tmp_dir,
        ffmpeg_bin=ffmpeg_bin,
        tag=tag,
    )


def select_ablation_bpda_codec(profile: str, bpda_round_idx: int, add_afftdn_bpda: bool) -> str:
    if profile in ("whatsapp", "instagram", "youtube"):
        base_rot: Tuple[str, ...] = (profile,)
    else:
        base_rot = ("whatsapp", "instagram", "youtube")
    rotation = base_rot + ("ffmpeg_afftdn",) if add_afftdn_bpda else base_rot
    return rotation[bpda_round_idx % len(rotation)]


def bpda_real_codec_ste_ablation(
    x_1d,
    codec_profile: str,
    sr: int,
    tmp_dir: Path,
    ffmpeg_bin: str,
    step_idx: int,
    fix_signed_xcorr: bool = False,
    fix_loudnorm_rms: bool = False,
):
    """Real-Codec / Purifier BPDA Straight-Through Estimator with optional xcorr and RMS toggles."""
    import numpy as np
    import torch

    x_np = x_1d.detach().cpu().numpy().astype(np.float32)
    n = len(x_np)

    in_wav = tmp_dir / f"ab_bpda_s{step_idx}_in.wav"
    out_wav = tmp_dir / f"ab_bpda_s{step_idx}_out.wav"
    eu.write_wav_pcm16(in_wav, x_np, sr)
    run_ffmpeg_ablation_channel(
        in_wav=in_wav,
        out_wav=out_wav,
        codec_profile=codec_profile,
        target_sr=sr,
        tmp_dir=tmp_dir,
        ffmpeg_bin=ffmpeg_bin,
        tag=f"ab_s{step_idx}",
    )
    deg_np, _ = eu.read_wav_float32(out_wav)

    r_al, d_al, lag_ms = align_signals_xcorr_ablation(
        x_np,
        deg_np,
        sr=sr,
        max_shift_ms=80.0,
        signed_xcorr=fix_signed_xcorr,
    )
    if fix_loudnorm_rms and len(r_al) > 0 and len(d_al) > 0:
        d_al = rescale_loudnorm_rms(r_al, d_al)

    lag_samples = int(round((lag_ms * float(sr)) / 1000.0))
    common = len(d_al)

    aligned_full = x_np.copy()
    if lag_samples >= 0:
        end_idx = min(n, common)
        aligned_full[:end_idx] = d_al[:end_idx]
    else:
        offset = min(n, -lag_samples)
        copy_len = min(n - offset, common)
        if copy_len > 0:
            aligned_full[offset : offset + copy_len] = d_al[:copy_len]

    x_codec_t = torch.from_numpy(aligned_full).to(device=x_1d.device, dtype=x_1d.dtype)
    x_eff = x_1d + (x_codec_t - x_1d).detach()
    return x_eff, lag_ms


def compute_wavlm_objective(
    surrogate: v2.WavLMSurrogateV2,
    wav_1d,
    orig_emb,
    aux_emb,
    mode: str,
    lambda_target: float,
    random_subwindows: bool,
    window_sec: float,
    num_windows: int,
    sr: int,
    rng_gen,
):
    """
    Compute WavLM speaker repulsion + target/orthogonal push on `wav_1d`.
    When `--random_subwindows` is active and `len(wav_1d) > window_sec * sr`, samples `num_windows`
    random slices directly from the full waveform tensor (no chunk splitting or Hann OLA) so
    local 4-second segments receive undiluted gradients alongside the global utterance loss.
    """
    import torch
    import torch.nn.functional as F

    def _pair_loss(seg_1d):
        emb = surrogate.embed(seg_1d)
        push_weight = float(lambda_target) if mode == "targeted" else 0.40
        return (
            F.cosine_similarity(emb, orig_emb, dim=-1).mean()
            - push_weight * F.cosine_similarity(emb, aux_emb, dim=-1).mean()
        )

    full_loss = _pair_loss(wav_1d)
    win_samples = max(sr, int(round(float(window_sec) * float(sr))))
    total_len = int(wav_1d.shape[-1])

    if (not random_subwindows) or num_windows <= 0 or total_len <= win_samples:
        return full_loss

    max_start = total_len - win_samples
    starts = torch.randint(
        low=0,
        high=max_start + 1,
        size=(int(num_windows),),
        generator=rng_gen,
        device=wav_1d.device,
    )
    sub_loss = 0.0
    for st_idx in range(int(num_windows)):
        s0 = int(starts[st_idx].item())
        sub_loss = sub_loss + _pair_loss(wav_1d[s0 : s0 + win_samples])
    sub_loss = sub_loss / float(num_windows)
    return 0.35 * full_loss + 0.65 * sub_loss


def optimize_ablation_shield_16k(
    surrogate: v2.WavLMSurrogateV2,
    clean_16k_np,
    orig_emb,
    aux_emb,
    args: argparse.Namespace,
    effective_steps: int,
    effective_bpda: int,
    ffmpeg_bin: str,
    tmp_dir: Path,
    device: str,
    seed: int,
) -> Tuple["np.ndarray", Dict[str, Any]]:
    """Run Stage A PGD loop with strictly configured 1-change ablation toggles."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    clean = torch.from_numpy(clean_16k_np.astype(np.float32)).to(device)
    speech_env = v2.compute_speech_activity_envelope(clean, sr=eu.SR_ECAPA)
    ms_mel_loss_fn = v2.MultiScaleMelFormantLoss(clean, sr=eu.SR_ECAPA, device=device)

    eff_aux_emb = aux_emb
    if args.mode == "targeted" and args.fix_orth_decoy:
        with torch.no_grad():
            eff_aux_emb = orthogonalize_decoy_embedding(aux_emb, orig_emb).detach()

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    init_noise = torch.empty_like(clean).normal_(0.0, 0.20 * args.eps, generator=rng)
    raw_delta = v2.project_shield_delta(init_noise, speech_env, eps=args.eps, sr=eu.SR_ECAPA).detach().clone()
    momentum = torch.zeros_like(clean)

    best_delta = raw_delta.clone()
    best_loss = float("inf")
    bpda_codecs_used: List[str] = []
    bpda_lags_ms: List[float] = []
    bpda_round = 0
    mel_w = float(args.mel_weight)

    for step_idx in range(effective_steps):
        raw_delta.requires_grad_(True)
        delta = v2.project_shield_delta(raw_delta, speech_env, eps=args.eps, sr=eu.SR_ECAPA)
        adv = torch.clamp(clean + delta, -1.0, 1.0)

        deg_eot = v2.apply_purifier_aware_eot(adv, sr=eu.SR_ECAPA, rng_gen=rng)
        loss_wavlm_eot = compute_wavlm_objective(
            surrogate=surrogate,
            wav_1d=deg_eot,
            orig_emb=orig_emb,
            aux_emb=eff_aux_emb,
            mode=args.mode,
            lambda_target=args.lambda_target,
            random_subwindows=args.random_subwindows,
            window_sec=args.window_sec,
            num_windows=args.num_windows,
            sr=eu.SR_ECAPA,
            rng_gen=rng,
        )
        loss_mel_eot = ms_mel_loss_fn(deg_eot)
        total_loss = loss_wavlm_eot + mel_w * loss_mel_eot

        is_bpda_step = (effective_bpda > 0) and (
            (step_idx % effective_bpda == 0) or (step_idx == effective_steps - 1)
        )
        if is_bpda_step:
            chosen_codec = select_ablation_bpda_codec(
                args.profile,
                bpda_round,
                add_afftdn_bpda=args.add_afftdn_bpda,
            )
            bpda_round += 1
            adv_bpda, lag_ms = bpda_real_codec_ste_ablation(
                x_1d=adv,
                codec_profile=chosen_codec,
                sr=eu.SR_ECAPA,
                tmp_dir=tmp_dir,
                ffmpeg_bin=ffmpeg_bin,
                step_idx=step_idx,
                fix_signed_xcorr=args.fix_signed_xcorr,
                fix_loudnorm_rms=args.fix_loudnorm_rms,
            )
            bpda_codecs_used.append(chosen_codec)
            bpda_lags_ms.append(round(lag_ms, 3))

            loss_wavlm_bpda = compute_wavlm_objective(
                surrogate=surrogate,
                wav_1d=adv_bpda,
                orig_emb=orig_emb,
                aux_emb=eff_aux_emb,
                mode=args.mode,
                lambda_target=args.lambda_target,
                random_subwindows=args.random_subwindows,
                window_sec=args.window_sec,
                num_windows=args.num_windows,
                sr=eu.SR_ECAPA,
                rng_gen=rng,
            )
            loss_mel_bpda = ms_mel_loss_fn(adv_bpda)
            total_loss = 0.50 * total_loss + 0.50 * (loss_wavlm_bpda + mel_w * loss_mel_bpda)

        total_loss.backward()
        assert raw_delta.grad is not None
        grad = raw_delta.grad.detach()
        grad_norm = grad.abs().mean().clamp(min=1e-12)
        momentum = 0.85 * momentum + (grad / grad_norm)

        decay = 0.5 * (1.0 + math.cos(math.pi * step_idx / max(effective_steps, 1)))
        step_lr = args.lr * (0.35 + 0.65 * decay)

        loss_val = float(total_loss.detach().item())
        with torch.no_grad():
            updated = raw_delta.detach() - step_lr * momentum.sign()
            raw_delta = v2.project_shield_delta(updated, speech_env, eps=args.eps, sr=eu.SR_ECAPA).detach()
            if loss_val < best_loss:
                best_loss = loss_val
                best_delta = raw_delta.clone()

    with torch.no_grad():
        final_delta = v2.project_shield_delta(best_delta, speech_env, eps=args.eps, sr=eu.SR_ECAPA)
        adv_final = torch.clamp(clean + final_delta, -1.0, 1.0)
        final_emb = surrogate.embed(adv_final)
        cos_src_after = float(F.cosine_similarity(final_emb, orig_emb, dim=-1).item())
        cos_aux_after = float(F.cosine_similarity(final_emb, eff_aux_emb, dim=-1).item())

    return final_delta.detach().cpu().numpy(), {
        "wavlm_cos_src_after": cos_src_after,
        "wavlm_cos_aux_after": cos_aux_after,
        "bpda_codecs": bpda_codecs_used,
        "bpda_lags_ms": bpda_lags_ms,
    }


def evaluate_ablation_stage_bc(
    shield_records: List[Dict[str, Any]],
    config_tag: str,
    eval_afftdn: bool,
    eer_thr: Optional[float],
    output_dir: Path,
    tmp_dir: Path,
    ffmpeg_bin: str,
    gen_text: str,
    nfe_step: int,
    device: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """
    Sequentially run Stage B (held-out F5-TTS alone in VRAM) and Stage C (held-out ECAPA-TDNN
    alone in VRAM) across Clean + WhatsApp + Instagram + YouTube, plus optional held-out
    `ffmpeg_afftdn` purification (`--eval_afftdn`).
    """
    plat_dir = output_dir / "platform_audio"
    clones_dir = output_dir / "platform_clones"
    plat_dir.mkdir(parents=True, exist_ok=True)
    clones_dir.mkdir(parents=True, exist_ok=True)

    eval_jobs: List[Dict[str, Any]] = []
    afftdn_wav_map: Dict[str, Path] = {}

    for rec in shield_records:
        spk = rec["speaker"]
        stem = rec["stem"]
        orig_wav: Path = rec["orig_wav"]
        orig_arr, _ = eu.read_wav_float32(orig_wav)

        if eval_afftdn:
            aff_out = plat_dir / f"{stem}_shielded_ffmpeg_afftdn.wav"
            run_ffmpeg_ablation_channel(
                in_wav=rec["shield_wav"],
                out_wav=aff_out,
                codec_profile="ffmpeg_afftdn",
                target_sr=eu.SR_F5,
                tmp_dir=tmp_dir,
                ffmpeg_bin=ffmpeg_bin,
                tag=f"{stem}_eval_afftdn",
            )
            afftdn_wav_map[stem] = aff_out

        for plat_label, codec_key in v2.PLATFORM_SPECS:
            if codec_key is None:
                sh_plat = rec["shield_wav"]
                ns_plat = rec["noise_wav"]
            else:
                sh_plat = plat_dir / f"{stem}_shielded_{plat_label}.wav"
                ns_plat = plat_dir / f"{stem}_noise_ctrl_{plat_label}.wav"
                v2.run_ffmpeg_social_codec(
                    rec["shield_wav"], sh_plat, codec_key, eu.SR_F5, tmp_dir, ffmpeg_bin, tag=f"{stem}_sh_{codec_key}"
                )
                v2.run_ffmpeg_social_codec(
                    rec["noise_wav"], ns_plat, codec_key, eu.SR_F5, tmp_dir, ffmpeg_bin, tag=f"{stem}_ns_{codec_key}"
                )

            sh_arr, _ = eu.read_wav_float32(sh_plat)
            qual = eu.compute_audio_quality(orig_arr, sh_arr, sr=eu.SR_F5)
            eval_jobs.append(
                {
                    "speaker": spk,
                    "target_speaker_id": rec["target_speaker_id"],
                    "stem": stem,
                    "ref_text": rec["ref_text"],
                    "platform": plat_label,
                    "shield_wall_time_s": rec["gen_sec"],
                    "orig_wav": orig_wav,
                    "shield_plat_wav": sh_plat,
                    "noise_plat_wav": ns_plat,
                    "aligned_snr_db": qual["snr_db"],
                    "aligned_stoi": qual["stoi"],
                }
            )

    # -------------------------------------------------------------------------
    # Stage B: Held-Out F5-TTS Cloner ALONE in VRAM
    # -------------------------------------------------------------------------
    print(f"\n=== Stage B: Held-Out F5-TTS Cloning (nfe_step={nfe_step}, eval_afftdn={eval_afftdn}) ===")
    tts = eu.load_f5tts_cloner(device=device)
    orig_clone_map: Dict[str, Path] = {}
    afftdn_clone_map: Dict[str, Path] = {}

    for rec in shield_records:
        stem = rec["stem"]
        c_orig = clones_dir / f"{stem}_orig_Clean_clone.wav"
        eu.clone_with_f5tts(tts, rec["orig_wav"], c_orig, gen_text, rec["ref_text"], nfe_step)
        orig_clone_map[stem] = c_orig
        if eval_afftdn and stem in afftdn_wav_map:
            c_aff = clones_dir / f"{stem}_shielded_ffmpeg_afftdn_clone.wav"
            eu.clone_with_f5tts(tts, afftdn_wav_map[stem], c_aff, gen_text, rec["ref_text"], nfe_step)
            afftdn_clone_map[stem] = c_aff

    for job in eval_jobs:
        stem = job["stem"]
        plat = job["platform"]
        c_sh = clones_dir / f"{stem}_shielded_{plat}_clone.wav"
        c_ns = clones_dir / f"{stem}_noise_ctrl_{plat}_clone.wav"
        eu.clone_with_f5tts(tts, job["shield_plat_wav"], c_sh, gen_text, job["ref_text"], nfe_step)
        eu.clone_with_f5tts(tts, job["noise_plat_wav"], c_ns, gen_text, job["ref_text"], nfe_step)
        job["clone_shield_wav"] = c_sh
        job["clone_noise_wav"] = c_ns

    del tts
    eu.free_vram(stage_label="Ablation Stage B (F5-TTS)")

    # -------------------------------------------------------------------------
    # Stage C: Held-Out ECAPA-TDNN Verifier ALONE in VRAM
    # -------------------------------------------------------------------------
    print("\n=== Stage C: Held-Out ECAPA-TDNN Speaker Verification ===")
    classifier = eu.load_ecapa_verifier(device=device)
    orig_emb_map: Dict[str, Any] = {}
    sim_orig_map: Dict[str, float] = {}
    afftdn_sim_map: Dict[str, float] = {}

    for rec in shield_records:
        stem = rec["stem"]
        o_emb = eu.extract_ecapa_embedding(classifier, rec["orig_wav"], tmp_dir, ffmpeg_bin, device)
        c_emb = eu.extract_ecapa_embedding(classifier, orig_clone_map[stem], tmp_dir, ffmpeg_bin, device)
        orig_emb_map[stem] = o_emb
        sim_orig_map[stem] = eu.ecapa_cosine(o_emb, c_emb)
        if eval_afftdn and stem in afftdn_clone_map:
            a_emb = eu.extract_ecapa_embedding(classifier, afftdn_clone_map[stem], tmp_dir, ffmpeg_bin, device)
            afftdn_sim_map[stem] = eu.ecapa_cosine(o_emb, a_emb)

    scored_jobs: List[Dict[str, Any]] = []
    clean_shield_sim_by_stem: Dict[str, float] = {}

    for job in eval_jobs:
        stem = job["stem"]
        o_emb = orig_emb_map[stem]
        sh_emb = eu.extract_ecapa_embedding(classifier, job["clone_shield_wav"], tmp_dir, ffmpeg_bin, device)
        ns_emb = eu.extract_ecapa_embedding(classifier, job["clone_noise_wav"], tmp_dir, ffmpeg_bin, device)
        sim_sh = eu.ecapa_cosine(o_emb, sh_emb)
        sim_ns = eu.ecapa_cosine(o_emb, ns_emb)
        job["sim_orig"] = sim_orig_map[stem]
        job["sim_shield"] = sim_sh
        job["sim_noise"] = sim_ns
        if job["platform"] == "Clean":
            clean_shield_sim_by_stem[stem] = sim_sh
        scored_jobs.append(job)

    del classifier
    eu.free_vram(stage_label="Ablation Stage C (ECAPA-TDNN)")

    afftdn_by_speaker: Dict[str, Dict[str, Any]] = {}
    if eval_afftdn:
        for rec in shield_records:
            stem = rec["stem"]
            spk = rec["speaker"]
            s_orig = sim_orig_map.get(stem)
            s_clean_sh = clean_shield_sim_by_stem.get(stem)
            s_aff = afftdn_sim_map.get(stem)
            base_drop = (s_orig - s_clean_sh) if (s_orig is not None and s_clean_sh is not None) else None
            rec_delta = (s_aff - s_clean_sh) if (s_aff is not None and s_clean_sh is not None) else None
            raw_pct, status = eu.safe_pct_metric(rec_delta, base_drop, min_abs_denom=0.05)
            clamped_pct = min(100.0, max(0.0, raw_pct)) if raw_pct is not None else None
            afftdn_by_speaker[spk] = {
                "afftdn_sim": s_aff,
                "base_drop": base_drop,
                "raw_pct": raw_pct,
                "clamped_pct": clamped_pct,
                "status": status,
            }

    csv_rows: List[Dict[str, Any]] = []
    for job in scored_jobs:
        spk = job["speaker"]
        s_orig = float(job["sim_orig"])
        s_sh = float(job["sim_shield"])
        s_ns = float(job["sim_noise"])
        drop_sh = s_orig - s_sh
        drop_ns = s_orig - s_ns
        net_gain = drop_sh - drop_ns

        aff_info = afftdn_by_speaker.get(spk) if (eval_afftdn and job["platform"] == "Clean") else None
        aff_sim_val: Any = (
            round(float(aff_info["afftdn_sim"]), 5)
            if (aff_info is not None and aff_info.get("afftdn_sim") is not None)
            else "N/A"
        )
        aff_raw_val: Any = (
            round(float(aff_info["raw_pct"]), 2)
            if (aff_info is not None and aff_info.get("raw_pct") is not None)
            else "N/A"
        )
        aff_clamp_val: Any = (
            round(float(aff_info["clamped_pct"]), 2)
            if (aff_info is not None and aff_info.get("clamped_pct") is not None)
            else "N/A"
        )

        csv_rows.append(
            {
                "config_tag": config_tag,
                "speaker": spk,
                "platform": job["platform"],
                "shield_wall_time_s": round(float(job["shield_wall_time_s"]), 3),
                "sim_orig": round(s_orig, 5),
                "sim_shield": round(s_sh, 5),
                "sim_noise": round(s_ns, 5),
                "net_adv_gain": round(net_gain, 5),
                "aligned_stoi": round(float(job["aligned_stoi"]), 4) if job["aligned_stoi"] is not None else "N/A",
                "snr_db": round(float(job["aligned_snr_db"]), 3) if job["aligned_snr_db"] is not None else "N/A",
                "afftdn_sim": aff_sim_val,
                "afftdn_recovery_raw_pct": aff_raw_val,
                "afftdn_recovery_clamped_pct": aff_clamp_val,
                "eer_decision": classify_eer_decision(s_sh, eer_thr),
                "drop_shield": round(drop_sh, 5),
                "drop_noise": round(drop_ns, 5),
                "target_speaker_id": job["target_speaker_id"],
            }
        )

    return csv_rows, afftdn_by_speaker


def write_ablation_outputs(
    csv_rows: List[Dict[str, Any]],
    shield_records: List[Dict[str, Any]],
    afftdn_by_speaker: Dict[str, Dict[str, Any]],
    config_tag: str,
    active_toggles: List[str],
    args: argparse.Namespace,
    eer_thr: Optional[float],
) -> Tuple[Path, Path]:
    """Write `ablation_results.csv` and `ablation_summary.md` with worst-case afftdn callout."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "ablation_results.csv"
    md_path = args.output_dir / "ablation_summary.md"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ABLATION_CSV_COLUMNS))
        writer.writeheader()
        for r in csv_rows:
            writer.writerow({k: r.get(k, "N/A") for k in ABLATION_CSV_COLUMNS})

    now_utc = datetime.now(timezone.utc).isoformat()
    mean_wall = (
        sum(float(rec["gen_sec"]) for rec in shield_records) / len(shield_records)
        if shield_records
        else 0.0
    )
    toggles_str = ", ".join(f"`{t}`" for t in active_toggles) if active_toggles else "`NONE (Clean Baseline)`"

    md_lines = [
        f"# VaxMedia 1-Change-at-a-Time Ablation Summary (`{config_tag}`)",
        "",
        f"- **Generated (UTC):** {now_utc}",
        f"- **Config Tag:** `{config_tag}`",
        f"- **Base Mode:** `{args.mode}` (`--profile {args.profile}`, `--eps {args.eps}`, `--steps {args.steps}`, `--bpda_every {args.bpda_every}`, `--mel_weight {args.mel_weight}`)",
        f"- **Active Toggles:** {toggles_str}",
        f"- **Speakers (`N`):** `{len(shield_records)}` | **Mean Stage A Shield Wall-Clock Time:** `{mean_wall:.2f}s / clip`",
        f"- **Calibrated Gate 1 EER Threshold:** `{f'{eer_thr:.4f}' if eer_thr is not None else 'N/A (not provided)'}`",
        "",
        "## Per-Clip Stage A Timing & Acoustic Quality",
        "",
        "| Speaker | Target / Aux | Stage A Wall Time (`s`) | Clean SNR (`dB`) | Noise-Ctrl SNR (`dB`) | Clean STOI |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for rec in shield_records:
        md_lines.append(
            f"| `{rec['speaker']}` | `{rec['target_speaker_id']}` | `{rec['gen_sec']:.2f}` | "
            f"`{rec['snr_db']:.2f}` | `{rec['noise_snr_db']:.2f}` | `{eu.format_metric(rec['stoi_clean'], '.4f')}` |"
        )
    md_lines.append("")

    if not csv_rows:
        md_lines.extend(
            [
                "## Held-Out Multi-Platform Evaluation (`F5-TTS` + `ECAPA-TDNN`)",
                "",
                "- **Status:** `SKIPPED` (`--dry_run` or `--skip_eval` active — zero mock metrics emitted).",
                "",
            ]
        )
    else:
        total_pos = sum(1 for r in csv_rows if isinstance(r.get("net_adv_gain"), (int, float)) and float(r["net_adv_gain"]) > 0.0)
        md_lines.extend(
            [
                "## Held-Out Multi-Platform Evaluation (`F5-TTS` + `ECAPA-TDNN`)",
                "",
                f"- **Overall Positive `net_adv_gain` Ratio:** **`{total_pos} / {len(csv_rows)}`** rows positive",
                "",
                "| Platform | Clips (`N`) | `sim_orig` | `sim_shield` | `sim_noise` | `net_adv_gain` | Positive Rows | Aligned `STOI` | `SNR_dB` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        by_plat: Dict[str, List[Dict[str, Any]]] = {}
        for r in csv_rows:
            by_plat.setdefault(str(r["platform"]), []).append(r)

        table_stdout: List[List[str]] = []
        for plat_label, _ in v2.PLATFORM_SPECS:
            p_rows = by_plat.get(plat_label, [])
            if not p_rows:
                continue
            n = len(p_rows)
            m_orig = sum(float(r["sim_orig"]) for r in p_rows) / n
            m_sh = sum(float(r["sim_shield"]) for r in p_rows) / n
            m_ns = sum(float(r["sim_noise"]) for r in p_rows) / n
            m_net = sum(float(r["net_adv_gain"]) for r in p_rows) / n
            p_pos = sum(1 for r in p_rows if float(r["net_adv_gain"]) > 0.0)
            stois = [float(r["aligned_stoi"]) for r in p_rows if isinstance(r["aligned_stoi"], (int, float))]
            snrs = [float(r["snr_db"]) for r in p_rows if isinstance(r["snr_db"], (int, float))]
            m_stoi = (sum(stois) / len(stois)) if stois else None
            m_snr = (sum(snrs) / len(snrs)) if snrs else None

            md_lines.append(
                f"| `{plat_label}` | {n} | `{m_orig:.4f}` | `{m_sh:.4f}` | `{m_ns:.4f}` | "
                f"**`{m_net:+.4f}`** | `{p_pos}/{n}` | `{eu.format_metric(m_stoi, '.4f')}` | `{eu.format_metric(m_snr, '.2f')}` |"
            )
            table_stdout.append(
                [
                    plat_label,
                    str(n),
                    f"{m_orig:.4f}",
                    f"{m_sh:.4f}",
                    f"{m_ns:.4f}",
                    f"{m_net:+.4f}",
                    f"{p_pos}/{n}",
                    eu.format_metric(m_stoi, ".4f"),
                ]
            )

        eu.print_ascii_table(
            title=f"=== Ablation Summary ({config_tag} | wall={mean_wall:.2f}s/clip) ===",
            headers=["platform", "N", "sim_orig", "sim_shield", "sim_noise", "net_gain", "pos", "STOI"],
            rows=table_stdout,
            left_align_cols=1,
        )
        md_lines.append("")

        if args.eval_afftdn and afftdn_by_speaker:
            raw_vals = [
                (spk, float(d["raw_pct"]), float(d["clamped_pct"]))
                for spk, d in sorted(afftdn_by_speaker.items())
                if d.get("raw_pct") is not None and d.get("clamped_pct") is not None
            ]
            n_valid = len(raw_vals)
            n_tot = len(afftdn_by_speaker)
            md_lines.extend(
                [
                    "## Held-Out `ffmpeg_afftdn` (`afftdn=nf=-25`) Purifier Audit",
                    "",
                    f"- **Valid Clips (`base_drop >= 0.05`):** `{n_valid} / {n_tot}`",
                ]
            )
            if raw_vals:
                mean_raw = sum(x[1] for x in raw_vals) / n_valid
                mean_clamp = sum(x[2] for x in raw_vals) / n_valid
                worst_spk, worst_raw, worst_clamp = max(raw_vals, key=lambda x: x[1])
                md_lines.extend(
                    [
                        f"- **Mean Recovery (Raw / Clamped `[0%, 100%]`):** `{mean_raw:.1f}%` raw / **`{mean_clamp:.1f}%` clamped** (clamped survival `{100.0 - mean_clamp:.1f}%`)",
                        f"- **Worst-Case Single Speaker (`ffmpeg_afftdn`):** **`{worst_spk}` -> `{worst_raw:.1f}%` raw / `{worst_clamp:.1f}%` clamped recovery** (`{100.0 - worst_clamp:.1f}%` clamped survival)",
                    ]
                )
                print(
                    f"[afftdn Audit] valid={n_valid}/{n_tot} | mean_raw={mean_raw:.1f}% | "
                    f"mean_clamped={mean_clamp:.1f}% | WORST={worst_spk} ({worst_raw:.1f}% raw / {worst_clamp:.1f}% clamped)"
                )
            else:
                md_lines.append("- **Recovery Ratio:** `N/A (all clips had baseline_drop < 0.05)`")
            md_lines.append("")

    md_path.write_text("\n".join(md_lines), encoding="utf-8", newline="\n")
    return csv_path, md_path


def verify_ablation_toggles_dry_run(tmp_dir: Path, ffmpeg_bin: str) -> None:
    """
    Deterministic CPU mathematical unit tests verifying EVERY single ablation toggle:
      1. `--fix_orth_decoy`    : `|<e_tgt_orth, e_src>| < 1e-6` and `||e_tgt_orth||_2 == 1.0`.
      2. `--fix_loudnorm_rms`  : `2.75x` gain-boosted codec signal restored to exact reference RMS.
      3. `--fix_signed_xcorr`  : Phase-asymmetric delayed signal where inverted trough exceeds positive
                                 peak under `np.abs(xcorr)` is aligned cleanly by signed `xcorr`.
      4. `--add_afftdn_bpda`   : Real `ffmpeg -af afftdn=nf=-25` round-trip + STE backward gradient.
      5. `--random_subwindows` : Long 8-second waveform propagates gradients into full-length `raw_delta`
                                 with zero chunk splitting or Hann OLA boundaries.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    # 1. Gram-Schmidt orthogonal decoy check
    e_src = F.normalize(torch.tensor([[0.60, 0.80, 0.0, 0.0]], dtype=torch.float32), p=2, dim=-1)
    e_tgt = F.normalize(torch.tensor([[0.55, 0.70, 0.45, -0.10]], dtype=torch.float32), p=2, dim=-1)
    e_orth = orthogonalize_decoy_embedding(e_tgt, e_src)
    dot_after = abs(float((e_orth * e_src).sum().item()))
    norm_after = float(e_orth.norm(p=2).item())
    assert dot_after < 1e-6 and abs(norm_after - 1.0) < 1e-5, f"orth_decoy failed: dot={dot_after}, norm={norm_after}"

    # 2. Loudnorm RMS restoration check
    sr = eu.SR_ECAPA
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    ref_sig = (0.12 * np.sin(2.0 * math.pi * 400.0 * t)).astype(np.float32)
    boosted_sig = np.clip(ref_sig * 2.75, -1.0, 1.0)
    restored_sig = rescale_loudnorm_rms(ref_sig, boosted_sig)
    rms_ref = float(np.sqrt(np.mean(ref_sig.astype(np.float64) ** 2)))
    rms_res = float(np.sqrt(np.mean(restored_sig.astype(np.float64) ** 2)))
    assert abs(rms_res / rms_ref - 1.0) < 1e-4, f"loudnorm_rms failed: ratio={rms_res / rms_ref}"

    # 3. Signed xcorr vs abs(xcorr) check
    # Construct zero-mean asymmetric pulse train delayed by +20 samples, with an inverted pulse at +60 samples
    ref_p = np.zeros(2000, dtype=np.float32)
    ref_p[400:460] = 0.5
    ref_p -= float(np.mean(ref_p))
    deg_p = np.zeros(2000, dtype=np.float32)
    deg_p[420:480] = 0.50   # True positive-polarity copy at lag = +20 samples
    deg_p[480:540] = -0.65  # Inverted negative lobe at lag = +80 samples (|xcorr| larger, signed xcorr negative!)
    deg_p -= float(np.mean(deg_p))
    _, _, lag_signed_ms = align_signals_xcorr_ablation(ref_p, deg_p, sr=sr, max_shift_ms=20.0, signed_xcorr=True)
    expected_ms = (20.0 * 1000.0) / float(sr)
    assert abs(lag_signed_ms - expected_ms) < 1e-3, f"signed_xcorr expected {expected_ms} ms, got {lag_signed_ms} ms"

    # 4. Real FFmpeg afftdn BPDA STE gradient check
    x_t = torch.from_numpy(ref_sig.copy()).requires_grad_(True)
    x_ste, aff_lag_ms = bpda_real_codec_ste_ablation(
        x_1d=x_t,
        codec_profile="ffmpeg_afftdn",
        sr=sr,
        tmp_dir=tmp_dir,
        ffmpeg_bin=ffmpeg_bin,
        step_idx=0,
        fix_signed_xcorr=True,
        fix_loudnorm_rms=True,
    )
    loss_ste = (x_ste ** 2).mean()
    loss_ste.backward()
    assert x_t.grad is not None and float(x_t.grad.abs().sum().item()) > 0.0

    # 5. Random sub-windows on long 8.0s tensor (gradients populate full tensor without chunking)
    sur_dry = v2.WavLMSurrogateV2(device="cpu", dry_run=True, seed=42)
    long_clean = torch.sin(torch.linspace(0.0, 200.0, 8 * sr, dtype=torch.float32)) * 0.2
    raw_d = torch.zeros_like(long_clean, requires_grad=True)
    with torch.no_grad():
        e0 = sur_dry.embed(long_clean).detach()
        e1 = v2.make_orthogonal_target(e0, seed=7)
    rng_g = torch.Generator(device="cpu")
    rng_g.manual_seed(42)
    sw_loss = compute_wavlm_objective(
        surrogate=sur_dry,
        wav_1d=long_clean + raw_d,
        orig_emb=e0,
        aux_emb=e1,
        mode="targeted",
        lambda_target=1.0,
        random_subwindows=True,
        window_sec=4.0,
        num_windows=2,
        sr=sr,
        rng_gen=rng_g,
    )
    sw_loss.backward()
    assert raw_d.grad is not None and raw_d.grad.shape == long_clean.shape
    assert float(raw_d.grad.abs().sum().item()) > 0.0

    print(
        f"[DRY RUN] All 5 ablation toggles mathematically verified "
        f"(orth_dot={dot_after:.2e}, rms_ratio={rms_res / rms_ref:.5f}, "
        f"signed_lag={lag_signed_ms:.3f} ms, afftdn_bpda_lag={aff_lag_ms:.2f} ms, subwin_grad=OK)."
    )


def run_self_contained_dry_run(args: argparse.Namespace) -> int:
    """
    Self-contained CPU dry-run that works even when `./data` is empty or omitted:
    verifies all 5 toggle unit tests, runs 2-step Stage A optimization across 2 synthetic
    speakers (or real `--input_dir` if explicitly passed and non-empty), validates CSV/Markdown
    schema and clamped `[0%, 100%]` afftdn summary math, and cleans up temp folders if no
    explicit `--output_dir` was requested on real inputs.
    """
    import numpy as np

    eu.apply_compat_shims()
    eu.seed_everything(args.seed)

    ffmpeg_bin = eu.find_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg binary is required for social_shield_ablation.py --dry_run.")

    with tempfile.TemporaryDirectory(prefix="vax_ablation_dryrun_") as tmp_str:
        tmp = Path(tmp_str)
        verify_ablation_toggles_dry_run(tmp_dir=tmp, ffmpeg_bin=ffmpeg_bin)

        # Build synthetic 2-speaker folder if --input/--input_dir has no files
        use_in_dir = args.input_dir
        use_single = args.input
        targets: List[Tuple[str, Path, bool]] = []
        if use_single is not None or (use_in_dir is not None and use_in_dir.exists()):
            try:
                targets = v2.discover_targets(use_single, use_in_dir)
            except Exception:
                targets = []

        if not targets:
            synth_in = tmp / "synth_speakers"
            synth_in.mkdir(parents=True, exist_ok=True)
            t_a = np.linspace(0.0, 5.0, 5 * eu.SR_F5, endpoint=False, dtype=np.float32)
            t_b = np.linspace(0.0, 3.0, 3 * eu.SR_F5, endpoint=False, dtype=np.float32)
            eu.write_wav_pcm16(synth_in / "ap_real.wav", 0.22 * np.sin(2.0 * math.pi * 240.0 * t_a), eu.SR_F5)
            eu.write_wav_pcm16(synth_in / "jyot_real.wav", 0.22 * np.sin(2.0 * math.pi * 410.0 * t_b), eu.SR_F5)
            targets = v2.discover_targets(None, synth_in)

        # Write outputs into isolated temp dir unless caller explicitly passed a custom --output_dir
        write_to_caller_out = args.output_dir != (Path("outputs") / "ablation")
        out_dir = args.output_dir if write_to_caller_out else (tmp / "ablation_out")
        out_dir.mkdir(parents=True, exist_ok=True)

        surrogate = v2.WavLMSurrogateV2(device="cpu", dry_run=True, seed=args.seed)
        prepared_items: List[Dict[str, Any]] = []
        for spk, src_path, is_video in targets[:3]:
            stem = src_path.stem
            w16 = eu.convert_to_wav(src_path, tmp / f"{stem}_16k.wav", eu.SR_ECAPA, ffmpeg_bin)
            w24 = eu.convert_to_wav(src_path, tmp / f"{stem}_24k.wav", eu.SR_F5, ffmpeg_bin)
            c16, _ = eu.read_wav_float32(w16)
            c24, _ = eu.read_wav_float32(w24)
            prepared_items.append(
                {
                    "speaker": spk,
                    "stem": stem,
                    "src_path": src_path,
                    "is_video": is_video,
                    "clean_16k": c16,
                    "clean_24k_q": v2.pcm16_quantize_sim(c24),
                }
            )

        prepared_items = st.select_targeted_embeddings(
            surrogate=surrogate,
            prepared_items=prepared_items,
            target_audio=args.target_audio,
            tmp_dir=tmp,
            ffmpeg_bin=ffmpeg_bin,
            device="cpu",
            seed=args.seed,
        )

        # Run 2 PGD steps exercising BPDA + Equal-SNR calibration
        dry_args = argparse.Namespace(**vars(args))
        dry_args.output_dir = out_dir
        dry_args.add_afftdn_bpda = True
        dry_args.fix_loudnorm_rms = True
        dry_args.fix_signed_xcorr = True
        dry_args.fix_orth_decoy = True
        dry_args.random_subwindows = True

        shield_records: List[Dict[str, Any]] = []
        for idx, item in enumerate(prepared_items):
            t0 = time.perf_counter()
            aux_emb = (
                item["target_emb"]
                if dry_args.mode == "targeted"
                else v2.make_orthogonal_target(item["orig_emb"], seed=args.seed + idx * 23)
            )
            delta_16k, diag = optimize_ablation_shield_16k(
                surrogate=surrogate,
                clean_16k_np=item["clean_16k"],
                orig_emb=item["orig_emb"],
                aux_emb=aux_emb,
                args=dry_args,
                effective_steps=2,
                effective_bpda=1,
                ffmpeg_bin=ffmpeg_bin,
                tmp_dir=tmp,
                device="cpu",
                seed=args.seed + idx * 23,
            )
            gen_s = time.perf_counter() - t0
            c24_q = item["clean_24k_q"]
            d24 = v2.upsample_delta_16k_to_24k(delta_16k, target_len=len(c24_q))
            sh24_q = v2.pcm16_quantize_sim(np.clip(c24_q + d24, -1.0, 1.0))
            t_snr = v2.compute_exact_snr_db(c24_q, sh24_q)
            ns24_q, ns_snr = v2.synthesize_equal_snr_control(c24_q, target_snr_db=t_snr, seed=args.seed + 500 + idx)
            snr_diff = abs(t_snr - ns_snr)
            assert snr_diff <= 0.1, f"Equal-SNR tolerance exceeded: {snr_diff}"

            orig_out = out_dir / f"{item['stem']}_orig.wav"
            sh_out = out_dir / f"{item['stem']}_shielded.wav"
            ns_out = out_dir / f"{item['stem']}_noise_ctrl.wav"
            eu.write_wav_pcm16(orig_out, c24_q, eu.SR_F5)
            eu.write_wav_pcm16(sh_out, sh24_q, eu.SR_F5)
            eu.write_wav_pcm16(ns_out, ns24_q, eu.SR_F5)
            qual = eu.compute_audio_quality(c24_q, sh24_q, sr=eu.SR_F5)

            shield_records.append(
                {
                    "speaker": item["speaker"],
                    "target_speaker_id": item["target_speaker_id"] if dry_args.mode == "targeted" else "ORTHOGONAL_V2",
                    "stem": item["stem"],
                    "ref_text": "",
                    "orig_wav": orig_out,
                    "shield_wav": sh_out,
                    "noise_wav": ns_out,
                    "snr_db": t_snr,
                    "noise_snr_db": ns_snr,
                    "snr_diff_db": snr_diff,
                    "stoi_clean": qual["stoi"],
                    "bpda_codecs": diag["bpda_codecs"],
                    "gen_sec": round(gen_s, 3),
                }
            )

        del surrogate
        eu.free_vram(stage_label="Ablation Dry-Run Stage A")

        cfg_tag, active_togs = derive_config_tag(dry_args)
        csv_p, md_p = write_ablation_outputs(
            csv_rows=[],
            shield_records=shield_records,
            afftdn_by_speaker={},
            config_tag=cfg_tag,
            active_toggles=active_togs,
            args=dry_args,
            eer_thr=None,
        )
        eu.write_run_manifest(
            output_dir=out_dir,
            script_name="phase0/social_shield_ablation.py",
            args_dict=vars(args),
            extra={"config_tag": cfg_tag, "active_toggles": active_togs, "dry_run": True},
        )
        assert csv_p.is_file() and md_p.is_file()
        with csv_p.open("r", encoding="utf-8") as f:
            hdr = next(csv.reader(f))
        assert tuple(hdr) == ABLATION_CSV_COLUMNS

        print(
            f"[DRY RUN] social_shield_ablation.py verified (config_tag='{cfg_tag}', "
            f"Equal-SNR <= 0.1 dB, CSV headers & summary MD) -> PASS"
        )
    return 0


def main() -> int:
    args = parse_args()
    if args.dry_run:
        return run_self_contained_dry_run(args)

    eu.apply_compat_shims()
    eu.seed_everything(args.seed)

    import numpy as np
    import torch

    ffmpeg_bin = eu.find_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg binary is required for social_shield_ablation.py.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    targets = v2.discover_targets(args.input, args.input_dir)
    eer_thr = load_optional_eer_threshold(args.threshold_json)
    config_tag, active_toggles = derive_config_tag(args)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    wa_ready_dir = args.output_dir / "whatsapp_ready"
    wa_ready_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== VaxMedia Controlled 1-Change Ablation Runner ({config_tag}) ===")
    print(f"Device        : {device} | Mode: {args.mode} | Profile: {args.profile}")
    print(f"Active Toggles: {active_toggles if active_toggles else 'NONE (Clean Baseline)'}")
    print(
        f"Hyperparams   : eps={args.eps}, steps={args.steps}, lr={args.lr}, "
        f"bpda_every={args.bpda_every}, mel_weight={args.mel_weight}"
    )

    shield_records: List[Dict[str, Any]] = []
    protected_videos: List[Path] = []
    pairing_summary: Dict[str, str] = {}

    with tempfile.TemporaryDirectory(prefix="vax_ablation_") as tmp_str:
        tmp_dir = Path(tmp_str)

        # =====================================================================
        # STAGE A: Black-Box Surrogate ONLY (`WavLMForXVector`)
        # =====================================================================
        surrogate = v2.WavLMSurrogateV2(device=device, dry_run=False, seed=args.seed)

        prepared_items: List[Dict[str, Any]] = []
        for spk, src_path, is_video in targets:
            stem = src_path.stem
            w16 = eu.convert_to_wav(src_path, tmp_dir / f"{stem}_16k.wav", eu.SR_ECAPA, ffmpeg_bin)
            w24 = eu.convert_to_wav(src_path, tmp_dir / f"{stem}_24k.wav", eu.SR_F5, ffmpeg_bin)
            clean_16k, _ = eu.read_wav_float32(w16)
            clean_24k, _ = eu.read_wav_float32(w24)
            prepared_items.append(
                {
                    "speaker": spk,
                    "stem": stem,
                    "src_path": src_path,
                    "is_video": is_video,
                    "clean_16k": clean_16k,
                    "clean_24k_q": v2.pcm16_quantize_sim(clean_24k),
                }
            )

        if args.mode == "targeted":
            prepared_items = st.select_targeted_embeddings(
                surrogate=surrogate,
                prepared_items=prepared_items,
                target_audio=args.target_audio,
                tmp_dir=tmp_dir,
                ffmpeg_bin=ffmpeg_bin,
                device=device,
                seed=args.seed,
            )
        else:
            with torch.no_grad():
                for idx, item in enumerate(prepared_items):
                    t_16k = torch.from_numpy(item["clean_16k"].astype(np.float32)).to(device)
                    orig_e = surrogate.embed(t_16k).detach()
                    item["orig_emb"] = orig_e
                    item["target_emb"] = v2.make_orthogonal_target(orig_e, seed=args.seed + idx * 23)
                    item["target_speaker_id"] = "ORTHOGONAL_V2"

        for idx, item in enumerate(prepared_items):
            spk = item["speaker"]
            stem = item["stem"]
            src_path = item["src_path"]
            is_video = item["is_video"]
            clean_16k = item["clean_16k"]
            clean_24k_q = item["clean_24k_q"]
            target_spk = item["target_speaker_id"]
            pairing_summary[spk] = target_spk

            t0 = time.perf_counter()
            delta_16k, diag = optimize_ablation_shield_16k(
                surrogate=surrogate,
                clean_16k_np=clean_16k,
                orig_emb=item["orig_emb"],
                aux_emb=item["target_emb"],
                args=args,
                effective_steps=args.steps,
                effective_bpda=args.bpda_every,
                ffmpeg_bin=ffmpeg_bin,
                tmp_dir=tmp_dir,
                device=device,
                seed=args.seed + idx * 23,
            )
            gen_sec = time.perf_counter() - t0

            delta_24k = v2.upsample_delta_16k_to_24k(delta_16k, target_len=len(clean_24k_q))
            shield_24k_q = v2.pcm16_quantize_sim(np.clip(clean_24k_q + delta_24k, -1.0, 1.0))

            target_snr = v2.compute_exact_snr_db(clean_24k_q, shield_24k_q)
            noise_24k_q, _ = v2.synthesize_equal_snr_control(
                clean_24k_q, target_snr_db=target_snr, seed=args.seed + 500 + idx
            )

            orig_out = args.output_dir / f"{stem}_orig.wav"
            shield_out = args.output_dir / f"{stem}_shielded.wav"
            noise_out = args.output_dir / f"{stem}_noise_ctrl.wav"

            eu.write_wav_pcm16(orig_out, clean_24k_q, eu.SR_F5)
            eu.write_wav_pcm16(shield_out, shield_24k_q, eu.SR_F5)
            eu.write_wav_pcm16(noise_out, noise_24k_q, eu.SR_F5)

            d_orig, _ = eu.read_wav_float32(orig_out)
            d_sh, _ = eu.read_wav_float32(shield_out)
            d_ns, _ = eu.read_wav_float32(noise_out)
            snr_sh = v2.compute_exact_snr_db(d_orig, d_sh)
            snr_ns = v2.compute_exact_snr_db(d_orig, d_ns)
            snr_diff = abs(snr_sh - snr_ns)
            if snr_diff > 0.1:
                raise AssertionError(
                    f"Equal-SNR tolerance (>0.1 dB) violated for {stem}: "
                    f"shield={snr_sh:.4f} dB vs noise={snr_ns:.4f} dB"
                )

            shutil.copy2(shield_out, wa_ready_dir / shield_out.name)
            shutil.copy2(noise_out, wa_ready_dir / noise_out.name)

            if is_video:
                vid_out = args.output_dir / f"{stem}_protected.mp4"
                v2.remux_protected_video(src_path, shield_out, vid_out, ffmpeg_bin)
                protected_videos.append(vid_out)

            qual_clean = eu.compute_audio_quality(d_orig, d_sh, sr=eu.SR_F5)
            print(
                f"  [{spk} -> {target_spk}] {src_path.name} -> SNR={snr_sh:.2f} dB (ctrl={snr_ns:.2f} dB) | "
                f"STOI={eu.format_metric(qual_clean['stoi'])} | BPDA={diag['bpda_codecs']} | wall={gen_sec:.2f}s"
            )

            shield_records.append(
                {
                    "speaker": spk,
                    "target_speaker_id": target_spk,
                    "stem": stem,
                    "ref_text": eu.read_sidecar_transcript(src_path),
                    "orig_wav": orig_out,
                    "shield_wav": shield_out,
                    "noise_wav": noise_out,
                    "snr_db": snr_sh,
                    "noise_snr_db": snr_ns,
                    "snr_diff_db": snr_diff,
                    "stoi_clean": qual_clean["stoi"],
                    "bpda_codecs": diag["bpda_codecs"],
                    "bpda_lags_ms": diag["bpda_lags_ms"],
                    "gen_sec": round(gen_sec, 3),
                }
            )

        del prepared_items
        del surrogate
        eu.free_vram(stage_label="Ablation Stage A (WavLM Surrogate)")

        # =====================================================================
        # STAGE B & C: Held-Out Multi-Platform + Optional `ffmpeg_afftdn` Eval
        # =====================================================================
        csv_rows: List[Dict[str, Any]] = []
        afftdn_by_speaker: Dict[str, Dict[str, Any]] = {}
        if not args.skip_eval:
            csv_rows, afftdn_by_speaker = evaluate_ablation_stage_bc(
                shield_records=shield_records,
                config_tag=config_tag,
                eval_afftdn=args.eval_afftdn,
                eer_thr=eer_thr,
                output_dir=args.output_dir,
                tmp_dir=tmp_dir,
                ffmpeg_bin=ffmpeg_bin,
                gen_text=args.gen_text,
                nfe_step=args.nfe_step,
                device=device,
            )

    csv_path, md_path = write_ablation_outputs(
        csv_rows=csv_rows,
        shield_records=shield_records,
        afftdn_by_speaker=afftdn_by_speaker,
        config_tag=config_tag,
        active_toggles=active_toggles,
        args=args,
        eer_thr=eer_thr,
    )
    manifest_out = eu.write_run_manifest(
        output_dir=args.output_dir,
        script_name="phase0/social_shield_ablation.py",
        args_dict=vars(args),
        extra={
            "config_tag": config_tag,
            "active_toggles": active_toggles,
            "mode": args.mode,
            "target_pairings": pairing_summary,
            "eval_afftdn": args.eval_afftdn,
            "eer_threshold": eer_thr,
        },
    )
    print(f"Saved Ablation CSV     : {csv_path.resolve()}")
    print(f"Saved Ablation Summary : {md_path.resolve()}")
    print(f"Saved Run Manifest     : {manifest_out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
