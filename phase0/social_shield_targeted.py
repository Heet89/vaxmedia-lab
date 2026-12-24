#!/usr/bin/env python3
"""
Phase 0 — VaxMedia Targeted Distant-Speaker Voice Shield (`phase0/social_shield_targeted.py`).

Silence-the-Mimic / TTS-Guard inspired derivative of `phase0/social_shield_v2.py` that keeps the
proven v2 compression-resistant architecture (300-3,400 Hz raised-cosine mid-band + RMS speech
envelope + 3-scale Log-Mel/formant disruption + real FFmpeg WhatsApp/IG/YT BPDA + lossless `.mp4`
remuxer + Equal-SNR control) and adds ONE research-backed upgrade:

  - Targeted Distant-Speaker Attraction Loss:
    At Stage A start (same `microsoft/wavlm-base-plus-sv` model, zero extra VRAM), clean WavLM
    embeddings are computed for all speakers in `--input_dir`. For each speaker `i`, the farthest
    real speaker `j* = argmin_{j != i} cos_sim(emb_i, emb_j)` is selected automatically (or an
    explicit `--target_audio <path>` is used for single-file `--input` mode; if single-file mode
    has no `--target_audio`, it safely falls back to the v2 Gram-Schmidt orthogonal vector).

    Loss:
      L_wavlm = cos_sim(emb_adv, emb_src) - lambda_target * cos_sim(emb_adv, emb_target)
      L_total = L_wavlm + 0.45 * MultiScaleMelFormantLoss

Strict Black-Box & T4 15 GB VRAM Invariants (`AGENTS.md`):
  - `ECAPA-TDNN` and `F5-TTS` NEVER appear in optimization loops or gradient graphs.
  - Sequential VRAM stages: Stage A (WavLM) -> free_vram() -> Stage B (F5-TTS) -> free_vram() ->
    Stage C (ECAPA-TDNN) -> free_vram().
  - Zero mock/fake evaluation metrics.
"""

from __future__ import annotations

import os

# Mandatory headless Matplotlib guard BEFORE any scientific/audio imports
os.environ["MPLBACKEND"] = "Agg"

import argparse
import csv
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_utils as eu  # noqa: E402
import social_shield_v2 as v2  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VaxMedia Targeted Social Shield: Distant-Speaker Attraction + Real-Codec BPDA Voice Shield."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Single input audio (.wav/.ogg/.mp3/.m4a) or video (.mp4/.mov) file to protect.",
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
        default=Path("outputs") / "social_targeted",
        help="Directory for shielded WAVs, protected MP4s, social_targeted_results.csv, and run_manifest.json.",
    )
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
        help="Run real FFmpeg codec round-trip + xcorr STE every N steps (default: 10).",
    )
    parser.add_argument(
        "--target_audio",
        type=Path,
        default=None,
        help="Optional explicit distant target speaker audio file (for single-file --input mode or override).",
    )
    parser.add_argument(
        "--lambda_target",
        type=float,
        default=1.0,
        help="Weight of distant real-speaker attraction loss `-lambda_target * cos(emb_adv, emb_target)` (default: 1.0).",
    )
    parser.add_argument(
        "--eval_platforms",
        action="store_true",
        help="Evaluate shielded + Equal-SNR noise control across Clean/WhatsApp/Instagram/YouTube via held-out F5-TTS + ECAPA-TDNN.",
    )
    parser.add_argument(
        "--gen_text",
        type=str,
        default=eu.DEFAULT_BENCHMARK_TEXT,
        help="Target text synthesized by held-out F5-TTS during --eval_platforms.",
    )
    parser.add_argument(
        "--nfe_step",
        type=int,
        default=32,
        help="Held-out F5-TTS flow-matching NFE steps (default: 32).",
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
        help="CPU verification of farthest-speaker pairing, real FFmpeg BPDA, <=0.1 dB Equal-SNR, and lossless MP4 remux.",
    )
    return parser.parse_args()


def select_targeted_embeddings(
    surrogate: v2.WavLMSurrogateV2,
    prepared_items: List[Dict[str, Any]],
    target_audio: Optional[Path],
    tmp_dir: Path,
    ffmpeg_bin: str,
    device: str,
    seed: int,
) -> List[Dict[str, Any]]:
    """
    Pre-compute clean WavLM embeddings for all speakers using the already-loaded Stage A surrogate
    (zero extra VRAM) and assign each speaker its distant real target embedding:
      1. If `--target_audio` is provided, use that audio's embedding for all inputs.
      2. Else if >= 2 speakers exist, select `j* = argmin_{j != i} cos_sim(emb_i, emb_j)`.
      3. Else (single file without `--target_audio`), fall back to v2 Gram-Schmidt orthogonal vector.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        for item in prepared_items:
            t_16k = torch.from_numpy(item["clean_16k"].astype(np.float32)).to(device)
            item["orig_emb"] = surrogate.embed(t_16k).detach()

        explicit_emb = None
        explicit_id = None
        if target_audio is not None:
            if not target_audio.exists() or not target_audio.is_file():
                raise FileNotFoundError(f"--target_audio file not found: {target_audio.resolve()}")
            tw16 = eu.convert_to_wav(target_audio, tmp_dir / "_explicit_target_16k.wav", eu.SR_ECAPA, ffmpeg_bin)
            t_np, _ = eu.read_wav_float32(tw16)
            explicit_emb = surrogate.embed(torch.from_numpy(t_np.astype(np.float32)).to(device)).detach()
            explicit_id = target_audio.stem.split("_")[0].lower()
            print(f"[Targeted Pairing] Using explicit --target_audio '{target_audio.name}' (id='{explicit_id}')")

        for idx, item in enumerate(prepared_items):
            src_emb = item["orig_emb"]
            if explicit_emb is not None:
                cos_pair = float(F.cosine_similarity(src_emb, explicit_emb, dim=-1).item())
                item["target_emb"] = explicit_emb
                item["target_speaker_id"] = explicit_id
                item["target_clean_cos"] = cos_pair
                print(
                    f"  [Pair] {item['speaker']} -> explicit target '{explicit_id}' "
                    f"(clean WavLM cos={cos_pair:+.4f})"
                )
                continue

            # Prefer strictly distinct speaker IDs; if duplicate speaker IDs exist, fall back to j != idx
            distinct_candidates = [j for j, other in enumerate(prepared_items) if other["speaker"] != item["speaker"]]
            candidates = distinct_candidates if distinct_candidates else [j for j in range(len(prepared_items)) if j != idx]

            if not candidates:
                orth_emb = v2.make_orthogonal_target(src_emb, seed=seed + idx * 23)
                item["target_emb"] = orth_emb
                item["target_speaker_id"] = "ORTHOGONAL_FALLBACK"
                item["target_clean_cos"] = 0.0
                print(
                    f"  [Pair] {item['speaker']} -> ORTHOGONAL_FALLBACK "
                    "(single file without --target_audio; using v2 Gram-Schmidt orthogonal vector)"
                )
                continue

            best_j = -1
            min_cos = float("inf")
            for j in candidates:
                c_val = float(F.cosine_similarity(src_emb, prepared_items[j]["orig_emb"], dim=-1).item())
                if c_val < min_cos:
                    min_cos = c_val
                    best_j = j

            tgt_item = prepared_items[best_j]
            item["target_emb"] = tgt_item["orig_emb"].detach()
            item["target_speaker_id"] = tgt_item["speaker"]
            item["target_clean_cos"] = min_cos
            print(
                f"  [Pair] {item['speaker']} -> farthest real speaker '{tgt_item['speaker']}' "
                f"(clean WavLM cos={min_cos:+.4f})"
            )

    return prepared_items


def optimize_targeted_shield_16k(
    surrogate: v2.WavLMSurrogateV2,
    clean_16k_np,
    orig_emb,
    target_emb,
    lambda_target: float,
    profile: str,
    eps: float,
    steps: int,
    lr: float,
    bpda_every: int,
    ffmpeg_bin: str,
    tmp_dir: Path,
    device: str,
    seed: int,
) -> Tuple["np.ndarray", Dict[str, Any]]:
    """
    Run Targeted Distant-Speaker Attraction + Hybrid Real-Codec BPDA + Purifier-Aware EOT PGD at 16 kHz.
    Returns `(delta_16k_np, diagnostics_dict)`.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    clean = torch.from_numpy(clean_16k_np.astype(np.float32)).to(device)
    speech_env = v2.compute_speech_activity_envelope(clean, sr=eu.SR_ECAPA)
    ms_mel_loss_fn = v2.MultiScaleMelFormantLoss(clean, sr=eu.SR_ECAPA, device=device)

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    init_noise = torch.empty_like(clean).normal_(0.0, 0.20 * eps, generator=rng)
    raw_delta = v2.project_shield_delta(init_noise, speech_env, eps=eps, sr=eu.SR_ECAPA).detach().clone()
    momentum = torch.zeros_like(clean)

    best_delta = raw_delta.clone()
    best_loss = float("inf")
    bpda_codecs_used: List[str] = []
    bpda_lags_ms: List[float] = []
    bpda_round = 0

    for step_idx in range(steps):
        raw_delta.requires_grad_(True)
        delta = v2.project_shield_delta(raw_delta, speech_env, eps=eps, sr=eu.SR_ECAPA)
        adv = torch.clamp(clean + delta, -1.0, 1.0)

        # Branch 1: Every-step differentiable purifier-aware + codec-proxy EOT
        deg_eot = v2.apply_purifier_aware_eot(adv, sr=eu.SR_ECAPA, rng_gen=rng)
        emb_eot = surrogate.embed(deg_eot)
        loss_wavlm_eot = (
            F.cosine_similarity(emb_eot, orig_emb, dim=-1).mean()
            - float(lambda_target) * F.cosine_similarity(emb_eot, target_emb, dim=-1).mean()
        )
        loss_mel_eot = ms_mel_loss_fn(deg_eot)
        total_loss = loss_wavlm_eot + 0.45 * loss_mel_eot

        # Branch 2: Every `--bpda_every` steps, run real FFmpeg codec round-trip + xcorr STE
        is_bpda_step = (bpda_every > 0) and ((step_idx % bpda_every == 0) or (step_idx == steps - 1))
        if is_bpda_step:
            chosen_codec = v2.select_bpda_codec(profile, bpda_round)
            bpda_round += 1
            adv_bpda, lag_ms = v2.bpda_real_codec_ste(
                x_1d=adv,
                codec_profile=chosen_codec,
                sr=eu.SR_ECAPA,
                tmp_dir=tmp_dir,
                ffmpeg_bin=ffmpeg_bin,
                step_idx=step_idx,
            )
            bpda_codecs_used.append(chosen_codec)
            bpda_lags_ms.append(round(lag_ms, 3))

            emb_bpda = surrogate.embed(adv_bpda)
            loss_wavlm_bpda = (
                F.cosine_similarity(emb_bpda, orig_emb, dim=-1).mean()
                - float(lambda_target) * F.cosine_similarity(emb_bpda, target_emb, dim=-1).mean()
            )
            loss_mel_bpda = ms_mel_loss_fn(adv_bpda)
            total_loss = 0.50 * total_loss + 0.50 * (loss_wavlm_bpda + 0.45 * loss_mel_bpda)

        total_loss.backward()
        assert raw_delta.grad is not None
        grad = raw_delta.grad.detach()
        grad_norm = grad.abs().mean().clamp(min=1e-12)
        momentum = 0.85 * momentum + (grad / grad_norm)

        decay = 0.5 * (1.0 + math.cos(math.pi * step_idx / max(steps, 1)))
        step_lr = lr * (0.35 + 0.65 * decay)

        loss_val = float(total_loss.detach().item())
        with torch.no_grad():
            updated = raw_delta.detach() - step_lr * momentum.sign()
            raw_delta = v2.project_shield_delta(updated, speech_env, eps=eps, sr=eu.SR_ECAPA).detach()
            if loss_val < best_loss:
                best_loss = loss_val
                best_delta = raw_delta.clone()

    with torch.no_grad():
        final_delta = v2.project_shield_delta(best_delta, speech_env, eps=eps, sr=eu.SR_ECAPA)
        adv_final = torch.clamp(clean + final_delta, -1.0, 1.0)
        final_emb = surrogate.embed(adv_final)
        cos_src_after = float(F.cosine_similarity(final_emb, orig_emb, dim=-1).item())
        cos_tgt_after = float(F.cosine_similarity(final_emb, target_emb, dim=-1).item())

    diag = {
        "wavlm_cos_src_after": cos_src_after,
        "wavlm_cos_tgt_after": cos_tgt_after,
        "bpda_rounds": len(bpda_codecs_used),
        "bpda_codecs": bpda_codecs_used,
        "bpda_lags_ms": bpda_lags_ms,
    }
    return final_delta.detach().cpu().numpy(), diag


def run_targeted_multi_platform_evaluation(
    shield_records: List[Dict[str, Any]],
    output_dir: Path,
    tmp_dir: Path,
    ffmpeg_bin: str,
    gen_text: str,
    nfe_step: int,
    lambda_target: float,
    device: str,
) -> List[Dict[str, Any]]:
    """
    Run held-out F5-TTS (Stage B) + ECAPA-TDNN (Stage C) across Clean, WhatsApp_Opus_16k,
    Instagram_AAC_96k, and YouTube_AAC_128k, attaching `target_speaker_id` and `lambda_target`.
    """
    rows = v2.run_multi_platform_evaluation(
        shield_records=shield_records,
        output_dir=output_dir,
        tmp_dir=tmp_dir,
        ffmpeg_bin=ffmpeg_bin,
        gen_text=gen_text,
        nfe_step=nfe_step,
        device=device,
    )
    target_by_speaker = {rec["speaker"]: rec["target_speaker_id"] for rec in shield_records}
    enriched: List[Dict[str, Any]] = []
    for row in rows:
        new_row = {
            "speaker": row["speaker"],
            "target_speaker_id": target_by_speaker.get(row["speaker"], "UNKNOWN"),
            "lambda_target": round(float(lambda_target), 4),
        }
        for k, val in row.items():
            if k != "speaker":
                new_row[k] = val
        enriched.append(new_row)
    return enriched


def print_targeted_summary_and_verdict(rows: List[Dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    by_plat: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_plat.setdefault(str(r["platform"]), []).append(r)

    table_rows: List[List[str]] = []
    plat_stats: Dict[str, Tuple[float, float, Optional[float]]] = {}

    for plat_label, _ in v2.PLATFORM_SPECS:
        p_rows = by_plat.get(plat_label, [])
        if not p_rows:
            continue
        n = len(p_rows)
        m_orig = sum(float(r["sim_orig"]) for r in p_rows) / n
        m_noise = sum(float(r["sim_noise_ctrl"]) for r in p_rows) / n
        m_shield = sum(float(r["sim_shield"]) for r in p_rows) / n
        m_drop = sum(float(r["drop_shield"]) for r in p_rows) / n
        m_net = sum(float(r["net_adv_gain"]) for r in p_rows) / n
        stois = [float(r["aligned_stoi_vs_orig"]) for r in p_rows if r["aligned_stoi_vs_orig"] != ""]
        m_stoi = (sum(stois) / len(stois)) if stois else None
        plat_stats[plat_label] = (m_drop, m_net, m_stoi)

        table_rows.append(
            [
                plat_label,
                str(n),
                eu.format_metric(m_orig, ".4f"),
                eu.format_metric(m_noise, ".4f"),
                eu.format_metric(m_shield, ".4f"),
                eu.format_metric(m_drop, "+.4f"),
                eu.format_metric(m_net, "+.4f"),
                eu.format_metric(m_stoi, ".4f"),
            ]
        )

    eu.print_ascii_table(
        title="=== Social Shield Targeted Multi-Platform Survival Table (Held-Out F5-TTS + ECAPA-TDNN) ===",
        headers=["platform", "N", "sim_orig", "sim_noise", "sim_shield", "drop_shield", "net_gain", "STOI"],
        rows=table_rows,
        left_align_cols=1,
    )
    print(f"Saved Platform CSV    : {csv_path.resolve()}")

    clean_drop, clean_net, clean_stoi = plat_stats.get("Clean", (0.0, 0.0, None))
    social_keys = [k for k in ("WhatsApp_Opus_16k", "Instagram_AAC_96k", "YouTube_AAC_128k") if k in plat_stats]
    min_social_drop = min((plat_stats[k][0] for k in social_keys), default=0.0)
    min_social_net = min((plat_stats[k][1] for k in social_keys), default=0.0)

    stoi_ok = (clean_stoi is not None) and (clean_stoi >= 0.85)
    clean_ok = clean_net >= 0.08
    social_ok = (min_social_drop >= 0.08) and (min_social_net >= 0.05)

    print("\n========= SOCIAL SHIELD TARGETED HONEST VERDICT =========")
    print("  Channel Note : PRELIMINARY FOR WHATSAPP (FFmpeg libopus/AAC transcode — verify real mobile app in Gate 3)")
    print(f"  Clean Direct : drop={clean_drop:+.4f} | net_gain={clean_net:+.4f} | STOI={eu.format_metric(clean_stoi)}")
    print(
        f"  Worst Social : min_drop={min_social_drop:+.4f} (target >= +0.08) | "
        f"min_net_gain={min_social_net:+.4f} (target >= +0.05)"
    )
    if stoi_ok and clean_ok and social_ok:
        print("  VERDICT      : PASS (Targeted Push Survived Clean + Opus 16k + IG AAC 96k + YT AAC 128k)")
    else:
        print("  VERDICT      : WEAK / TUNE NEEDED")
        if not stoi_ok:
            print("  Diagnostic   -> Clean STOI < 0.85 (or pystoi missing); reduce --eps (e.g. 0.015).")
        if not clean_ok or not social_ok:
            print("  Diagnostic   -> Compare against locked social_shield_v2.py; try --lambda_target 1.5 or --steps 80.")
    print("=========================================================")


def main() -> int:
    args = parse_args()
    eu.apply_compat_shims()
    eu.seed_everything(args.seed)

    import numpy as np
    import torch

    ffmpeg_bin = eu.find_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg binary is required for Targeted Social Shield BPDA codecs & video remuxing.")

    device = "cuda" if (torch.cuda.is_available() and not args.dry_run) else "cpu"
    targets = v2.discover_targets(args.input, args.input_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    wa_ready_dir = args.output_dir / "whatsapp_ready"
    wa_ready_dir.mkdir(parents=True, exist_ok=True)

    effective_steps = 3 if args.dry_run else args.steps
    effective_bpda = 1 if args.dry_run else args.bpda_every

    print("=== VaxMedia Social Shield Targeted (Distant-Speaker Attraction + Real-Codec BPDA) ===")
    print(f"Device       : {device} | Dry-run: {args.dry_run} | Profile: {args.profile}")
    print(
        f"Hyperparams  : eps={args.eps}, steps={effective_steps}, lr={args.lr}, "
        f"bpda_every={effective_bpda}, lambda_target={args.lambda_target}"
    )
    print(f"Targets      : {len(targets)} file(s) -> {', '.join(p.name for _, p, _ in targets)}")

    shield_records: List[Dict[str, Any]] = []
    protected_videos: List[Path] = []
    pairing_summary: Dict[str, str] = {}

    with tempfile.TemporaryDirectory(prefix="vax_social_targeted_") as tmp_str:
        tmp_dir = Path(tmp_str)

        if args.dry_run:
            v2.verify_video_remux_dry_run(tmp_dir=tmp_dir, ffmpeg_bin=ffmpeg_bin)

        # =====================================================================
        # STAGE A: Black-Box Surrogate ONLY (WavLM) -> Pair + Targeted PGD + Remux
        # =====================================================================
        surrogate = v2.WavLMSurrogateV2(device=device, dry_run=args.dry_run, seed=args.seed)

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

        prepared_items = select_targeted_embeddings(
            surrogate=surrogate,
            prepared_items=prepared_items,
            target_audio=args.target_audio,
            tmp_dir=tmp_dir,
            ffmpeg_bin=ffmpeg_bin,
            device=device,
            seed=args.seed,
        )

        for idx, item in enumerate(prepared_items):
            spk = item["speaker"]
            stem = item["stem"]
            src_path: Path = item["src_path"]
            is_video: bool = item["is_video"]
            clean_16k = item["clean_16k"]
            clean_24k_q = item["clean_24k_q"]
            target_spk = item["target_speaker_id"]
            pairing_summary[spk] = target_spk

            t0 = time.perf_counter()
            delta_16k, diag = optimize_targeted_shield_16k(
                surrogate=surrogate,
                clean_16k_np=clean_16k,
                orig_emb=item["orig_emb"],
                target_emb=item["target_emb"],
                lambda_target=args.lambda_target,
                profile=args.profile,
                eps=args.eps,
                steps=effective_steps,
                lr=args.lr,
                bpda_every=effective_bpda,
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

            # Verify exact on-disk Equal-SNR calibration within <= 0.1 dB tolerance
            d_orig, _ = eu.read_wav_float32(orig_out)
            d_sh, _ = eu.read_wav_float32(shield_out)
            d_ns, _ = eu.read_wav_float32(noise_out)
            snr_sh = v2.compute_exact_snr_db(d_orig, d_sh)
            snr_ns = v2.compute_exact_snr_db(d_orig, d_ns)
            snr_diff = abs(snr_sh - snr_ns)
            if snr_diff > 0.1:
                raise AssertionError(
                    f"Equal-SNR tolerance (>0.1 dB) violated for {stem}: "
                    f"shield={snr_sh:.4f} dB vs noise={snr_ns:.4f} dB (diff={snr_diff:.4f} dB)"
                )

            shutil.copy2(shield_out, wa_ready_dir / shield_out.name)
            shutil.copy2(noise_out, wa_ready_dir / noise_out.name)

            if is_video:
                vid_out = args.output_dir / f"{stem}_protected.mp4"
                v2.remux_protected_video(src_path, shield_out, vid_out, ffmpeg_bin)
                protected_videos.append(vid_out)
                print(f"  [Video Remux] Saved creator-ready video -> {vid_out.name}")

            qual_clean = eu.compute_audio_quality(d_orig, d_sh, sr=eu.SR_F5)
            print(
                f"  [{spk} -> {target_spk}] {src_path.name} -> SNR={snr_sh:.2f} dB (ctrl={snr_ns:.2f} dB, "
                f"diff={snr_diff:.4f} dB) | STOI={eu.format_metric(qual_clean['stoi'])} | "
                f"WavLM(src={diag['wavlm_cos_src_after']:+.3f}, tgt={diag['wavlm_cos_tgt_after']:+.3f}) | "
                f"BPDA={diag['bpda_codecs']} | {gen_sec:.2f}s"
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
        eu.free_vram(stage_label="Social Shield Targeted Stage A (WavLM Surrogate)")

        # =====================================================================
        # STAGE B & C: Optional Multi-Platform Benchmark (`--eval_platforms`)
        # =====================================================================
        if args.eval_platforms and not args.dry_run:
            eval_rows = run_targeted_multi_platform_evaluation(
                shield_records=shield_records,
                output_dir=args.output_dir,
                tmp_dir=tmp_dir,
                ffmpeg_bin=ffmpeg_bin,
                gen_text=args.gen_text,
                nfe_step=args.nfe_step,
                lambda_target=args.lambda_target,
                device=device,
            )
            print_targeted_summary_and_verdict(
                rows=eval_rows,
                csv_path=args.output_dir / "social_targeted_results.csv",
            )
        elif args.dry_run:
            max_diff = max(float(r["snr_diff_db"]) for r in shield_records)
            codecs_seen = sorted({c for r in shield_records for c in r["bpda_codecs"]})
            if len(shield_records) >= 2:
                for rec in shield_records:
                    if rec["target_speaker_id"] == rec["speaker"]:
                        raise AssertionError(f"Self-pairing detected for speaker '{rec['speaker']}'!")
            print(
                f"\n[DRY RUN] Farthest-speaker pairing verified: {pairing_summary} | "
                f"Real FFmpeg BPDA codecs verified: {codecs_seen} | "
                f"Max |SNR_shield - SNR_noise| = {max_diff:.4f} dB (<= 0.1000 dB) -> PASS"
            )

    manifest_out = eu.write_run_manifest(
        output_dir=args.output_dir,
        script_name="phase0/social_shield_targeted.py",
        args_dict=vars(args),
        extra={
            "profile": args.profile,
            "lambda_target": args.lambda_target,
            "target_pairings": pairing_summary,
            "num_targets": len(shield_records),
            "protected_videos": [p.name for p in protected_videos],
            "eval_platforms_executed": bool(args.eval_platforms and not args.dry_run),
            "bpda_codecs_tested": sorted({c for r in shield_records for c in r["bpda_codecs"]}),
        },
    )
    print(f"Saved Protected WAVs  : {args.output_dir.resolve()}")
    print(f"Saved Run Manifest    : {manifest_out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
