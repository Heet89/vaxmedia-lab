#!/usr/bin/env python3
"""
Phase 0 — VaxMedia Social Shield v2 (`phase0/social_shield_v2.py`).

Compression-resistant and purifier-aware black-box voice shield engineered for social
platforms (WhatsApp Opus 16k VoIP, Instagram Reels AAC 96k + loudnorm, YouTube Shorts/Video
AAC 128k + loudnorm) and lossless `.mp4` / `.mov` creator video remuxing.

Core Architecture (Strict Black-Box & T4 15 GB Sequential VRAM Safe):
  1. Multi-Objective Black-Box Surrogate Loss:
     - `microsoft/wavlm-base-plus-sv` embedding repulsion + Gram-Schmidt orthogonal push.
     - Multi-Scale Differentiable Log-Mel & Formant Peak Disruption across 3 STFT window
       resolutions (256, 512, 1024) in the 250-3,600 Hz vocal-tract band.
     - Psychoacoustic 300-3,400 Hz raised-cosine FFT bandpass + short-time RMS speech-activity
       masking (zero hiss in pauses; >8 kHz voice air preserved at 24 kHz export).
  2. Hybrid Real-Codec BPDA + Purifier-Aware EOT Loop:
     - Every step: differentiable low-pass (3.4-6.8 kHz), gain/LUFS shift (0.80-1.20),
       differentiable soft Wiener spectral-gate purifier proxy, and quantization floor noise.
     - Every `--bpda_every` steps: real `ffmpeg` codec encode/decode round-trip (`libopus 16k`,
       `aac 96k + loudnorm`, `aac 128k + loudnorm`), phase-aligned via `align_signals_xcorr()`
       with Straight-Through Estimator (`x_eff = x + (x_codec_aligned - x).detach()`).
  3. Creator-Ready Lossless Video Remuxer:
     - Extracts audio from `.mp4`/`.mov`, shields voice, and remuxes `-c:v copy -c:a aac -b:a 192k`
       into `<stem>_protected.mp4` without re-encoding video frames.
  4. Honest Multi-Platform Evaluation (`--eval_platforms`):
     - Stage A (WavLM) -> free_vram() -> Stage B (FFmpeg platforms + F5-TTS) -> free_vram() ->
       Stage C (ECAPA-TDNN + aligned STOI/SNR) -> free_vram() -> `social_v2_results.csv`.
"""

from __future__ import annotations

import os

# Mandatory headless Matplotlib guard BEFORE any scientific/audio imports
os.environ["MPLBACKEND"] = "Agg"

import argparse
import csv
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_utils as eu  # noqa: E402

SURROGATE_REPO = "microsoft/wavlm-base-plus-sv"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".m4v"}
SUPPORTED_PROFILES = ("whatsapp", "instagram", "youtube", "all_social")
PLATFORM_SPECS = (
    ("Clean", None),
    ("WhatsApp_Opus_16k", "whatsapp"),
    ("Instagram_AAC_96k", "instagram"),
    ("YouTube_AAC_128k", "youtube"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VaxMedia Social Shield v2: Hybrid Real-Codec BPDA + Purifier-Aware Black-Box Voice Shield."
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
        default=Path("outputs") / "social_v2",
        help="Directory for shielded WAVs, protected MP4s, social_v2_results.csv, and run_manifest.json.",
    )
    parser.add_argument(
        "--profile",
        choices=SUPPORTED_PROFILES,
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
        help="CPU verification of real FFmpeg Opus/AAC+loudnorm BPDA, xcorr STE, <=0.1 dB Equal-SNR, and lossless MP4 remux.",
    )
    return parser.parse_args()


def discover_targets(single_input: Optional[Path], input_dir: Optional[Path]) -> List[Tuple[str, Path, bool]]:
    """
    Resolve input targets as list of `(speaker_id, path, is_video)`.
    Fails loudly on missing paths or unsupported extensions.
    """
    if single_input is not None and input_dir is not None:
        raise ValueError("Specify either --input <file> OR --input_dir <folder>, not both.")

    allowed_exts = eu.AUDIO_EXTENSIONS | VIDEO_EXTENSIONS
    skip_markers = (
        "_shielded",
        "_noise_ctrl",
        "_protected",
        "_clone",
        "_cloned",
        "_indic_cloned",
        "_orig",
    )

    if single_input is not None:
        if not single_input.exists() or not single_input.is_file():
            raise FileNotFoundError(f"--input file not found: {single_input.resolve()}")
        ext = single_input.suffix.lower()
        if ext not in allowed_exts:
            raise ValueError(f"Unsupported input extension '{ext}' for {single_input.name}.")
        spk = single_input.stem.split("_")[0].lower()
        return [(spk, single_input, ext in VIDEO_EXTENSIONS)]

    folder = input_dir if input_dir is not None else Path("data")
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"--input_dir directory not found: {folder.resolve()}")

    targets: List[Tuple[str, Path, bool]] = []
    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext not in allowed_exts:
            continue
        low_stem = p.stem.lower()
        if any(m in low_stem for m in skip_markers):
            continue
        spk = low_stem.split("_")[0]
        targets.append((spk, p, ext in VIDEO_EXTENSIONS))

    if not targets:
        raise RuntimeError(f"No valid audio/video input files discovered in {folder.resolve()}")
    return targets


# ---------------------------------------------------------------------------
# Differentiable Psychoacoustic Masking, Multi-Scale Mel Loss, & Purifier EOT
# ---------------------------------------------------------------------------


def build_bandpass_mask(num_samples: int, sr: int, f_low: float, f_high: float, roll_hz: float, device: str):
    """Smooth raised-cosine rFFT mask for [f_low, f_high] Hz."""
    import torch

    freqs = torch.fft.rfftfreq(num_samples, d=1.0 / float(sr), device=device)
    mask = torch.ones_like(freqs)
    if f_low > 0.0:
        low_edge = torch.clamp((freqs - (f_low - roll_hz)) / max(roll_hz, 1.0), 0.0, 1.0)
        mask = mask * (0.5 - 0.5 * torch.cos(math.pi * low_edge))
    high_edge = torch.clamp(((f_high + roll_hz) - freqs) / max(roll_hz, 1.0), 0.0, 1.0)
    mask = mask * (0.5 - 0.5 * torch.cos(math.pi * high_edge))
    return mask


def fft_bandpass(wav_1d, sr: int, f_low: float = 300.0, f_high: float = 3400.0, roll_hz: float = 60.0):
    import torch

    n = wav_1d.shape[-1]
    spec = torch.fft.rfft(wav_1d, n=n, dim=-1)
    mask = build_bandpass_mask(n, sr=sr, f_low=f_low, f_high=f_high, roll_hz=roll_hz, device=wav_1d.device)
    return torch.fft.irfft(spec * mask, n=n, dim=-1)


def compute_speech_activity_envelope(clean_1d, sr: int = eu.SR_ECAPA):
    """Short-time RMS speech-activity envelope gating silent pauses to prevent audible hiss."""
    import torch
    import torch.nn.functional as F

    win = int(0.025 * sr)
    hop = int(0.010 * sr)
    x_sq = clean_1d.unsqueeze(0).unsqueeze(0) ** 2
    kernel = torch.ones((1, 1, win), device=clean_1d.device, dtype=clean_1d.dtype) / float(win)
    pad = win // 2
    rms_frames = torch.sqrt(F.conv1d(F.pad(x_sq, (pad, pad)), kernel, stride=hop) + 1e-10)
    rms_up = F.interpolate(rms_frames, size=clean_1d.shape[-1], mode="linear", align_corners=False).squeeze()

    p95 = torch.quantile(rms_up.detach(), 0.95).clamp(min=1e-4)
    norm_env = torch.clamp(rms_up / p95, 0.0, 1.0)
    gated = torch.where(norm_env > 0.08, torch.pow(norm_env, 0.62), norm_env * 0.08)
    return torch.clamp(gated, 0.0, 1.0).detach()


def project_shield_delta(raw_delta, speech_env, eps: float, sr: int = eu.SR_ECAPA):
    """Constrain perturbation to 300-3,400 Hz mid-band, RMS speech activity, and [-eps, +eps]."""
    import torch

    bp = fft_bandpass(raw_delta, sr=sr, f_low=300.0, f_high=3400.0, roll_hz=60.0)
    bound = eps * speech_env
    clamped = torch.clamp(bp, -bound, bound)
    clean_bp = fft_bandpass(clamped, sr=sr, f_low=300.0, f_high=3400.0, roll_hz=60.0)
    return torch.clamp(clean_bp, -eps, eps)


def build_mel_basis(
    sr: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 250.0,
    f_max: float = 3600.0,
    device: str = "cpu",
):
    """Pure-PyTorch Mel filterbank targeting vocal-tract formants (F1/F2/F3)."""
    import torch

    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    m_pts = torch.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2, device=device)
    hz_pts = mel_to_hz(m_pts)
    fft_freqs = torch.linspace(0.0, sr / 2.0, n_fft // 2 + 1, device=device)

    fb = torch.zeros((n_mels, n_fft // 2 + 1), device=device)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - left) / torch.clamp(center - left, min=1e-5)
        down = (right - fft_freqs) / torch.clamp(right - center, min=1e-5)
        fb[m] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb / torch.clamp(fb.sum(dim=-1, keepdim=True), min=1e-8)


class MultiScaleMelFormantLoss:
    """
    Multi-scale differentiable log-Mel & spectral-formant divergence loss across 3 STFT
    resolutions (256, 512, 1024) to disrupt Mel-conditioned zero-shot cloners (e.g. F5-TTS)
    without accessing any white-box cloner weights.
    """

    SCALES = (
        (256, 256, 80, 48),   # 16 ms window, 5 ms hop
        (512, 400, 160, 64),  # 25 ms window, 10 ms hop
        (1024, 800, 240, 80), # 50 ms window, 15 ms hop
    )

    def __init__(self, clean_1d, sr: int, device: str):
        import torch

        self.specs: List[Dict[str, Any]] = []
        self.smooth_kernel = torch.tensor([[[0.2, 0.2, 0.2, 0.2, 0.2]]], device=device, dtype=clean_1d.dtype)

        with torch.no_grad():
            for n_fft, win_len, hop_len, n_mels in self.SCALES:
                fb = build_mel_basis(sr=sr, n_fft=n_fft, n_mels=n_mels, device=device)
                win = torch.hann_window(win_len, device=device)
                c_mel = self._log_mel(clean_1d, fb, win, n_fft, hop_len)
                c_mean = c_mel.mean(dim=-1)
                c_std = c_mel.std(dim=-1, unbiased=False) + 1e-6
                c_peaks = self._formant_peaks(c_mel)
                self.specs.append(
                    {
                        "n_fft": n_fft,
                        "hop": hop_len,
                        "fb": fb,
                        "win": win,
                        "c_mel": c_mel.detach(),
                        "c_mean": c_mean.detach(),
                        "c_std": c_std.detach(),
                        "c_peaks": c_peaks.detach(),
                    }
                )

    @staticmethod
    def _log_mel(wav_1d, fb, win, n_fft: int, hop: int):
        import torch

        stft = torch.stft(
            wav_1d.unsqueeze(0),
            n_fft=n_fft,
            hop_length=hop,
            win_length=win.numel(),
            window=win,
            center=True,
            return_complex=True,
        )
        power = stft.abs().squeeze(0) ** 2
        return torch.log(torch.clamp(torch.matmul(fb, power), min=1e-7))

    def _formant_peaks(self, log_mel):
        """Extract local formant spectral prominence along frequency axis [M, T]."""
        import torch.nn.functional as F

        # Smooth across Mel frequency bins for each time frame: [T, 1, M]
        mel_t = log_mel.transpose(0, 1).unsqueeze(1)
        smoothed = F.conv1d(F.pad(mel_t, (2, 2), mode="replicate"), self.smooth_kernel).squeeze(1)
        return (mel_t.squeeze(1) - smoothed).transpose(0, 1)

    def __call__(self, adv_1d):
        import torch.nn.functional as F

        total = 0.0
        for sp in self.specs:
            a_mel = self._log_mel(adv_1d, sp["fb"], sp["win"], sp["n_fft"], sp["hop"])
            a_mean = a_mel.mean(dim=-1)
            a_std = a_mel.std(dim=-1, unbiased=False) + 1e-6
            a_peaks = self._formant_peaks(a_mel)

            c_cent = sp["c_mel"] - sp["c_mean"].unsqueeze(-1)
            a_cent = a_mel - a_mean.unsqueeze(-1)
            frame_cos = F.cosine_similarity(a_cent, c_cent, dim=0).mean()

            stat_cos = 0.5 * (
                F.cosine_similarity(a_mean.unsqueeze(0), sp["c_mean"].unsqueeze(0)).squeeze()
                + F.cosine_similarity(a_std.unsqueeze(0), sp["c_std"].unsqueeze(0)).squeeze()
            )
            peak_cos = F.cosine_similarity(a_peaks, sp["c_peaks"], dim=0).mean()
            total = total + (0.40 * frame_cos + 0.35 * stat_cos + 0.25 * peak_cos)

        return total / float(len(self.specs))


def apply_purifier_aware_eot(wav_1d, sr: int, rng_gen):
    """
    Fast differentiable EOT degradation applied at EVERY PGD step:
      1. Random gain / LUFS loudness shift in [0.80, 1.20]
      2. Random micro frame-alignment shift (+/- 64 samples)
      3. Random low-pass bandwidth ceiling in [3,400 Hz, 6,800 Hz]
      4. Differentiable soft Wiener spectral-gate & temporal smoothing (purifier proxy)
      5. Tiny Gaussian quantization floor noise
    """
    import torch
    import torch.nn.functional as F

    u = torch.rand(5, generator=rng_gen, device=wav_1d.device, dtype=wav_1d.dtype)
    gain = 0.80 + 0.40 * float(u[0].item())
    cutoff_hz = 3400.0 + 3400.0 * float(u[1].item())
    wiener_beta = 0.60 + 1.80 * float(u[2].item())
    noise_std = 0.0004 + 0.0016 * float(u[3].item())
    shift = int((float(u[4].item()) * 2.0 - 1.0) * 64)

    y = wav_1d * gain
    if shift != 0:
        y = torch.roll(y, shifts=shift, dims=-1)
    y = fft_bandpass(y, sr=sr, f_low=0.0, f_high=cutoff_hz, roll_hz=120.0)

    # Differentiable spectral-gate & temporal magnitude smoothing proxy (trains delta onto strong formants)
    n_fft = 512
    hop = 160
    win = torch.hann_window(400, device=y.device, dtype=y.dtype)
    orig_len = y.shape[-1]
    stft = torch.stft(
        y.unsqueeze(0),
        n_fft=n_fft,
        hop_length=hop,
        win_length=400,
        window=win,
        center=True,
        return_complex=True,
    )  # [1, F, T]
    mag = stft.abs()
    power = mag ** 2
    # Estimate per-frequency noise floor via 20th-percentile frame energy
    noise_floor = torch.quantile(power.detach(), 0.20, dim=-1, keepdim=True) + 1e-9
    wiener_gain = power / (power + wiener_beta * noise_floor)
    # Slight 3-frame temporal smoothing of spectral magnitude
    sm_kernel = torch.tensor([[[0.2, 0.6, 0.2]]], device=y.device, dtype=y.dtype)
    f_bins = mag.shape[1]
    mag_2d = (mag * wiener_gain).reshape(f_bins, 1, -1)
    mag_smooth = F.conv1d(F.pad(mag_2d, (1, 1), mode="replicate"), sm_kernel).reshape_as(mag)
    unit_phase = stft / (mag + 1e-8)
    y_pur = torch.istft(
        mag_smooth * unit_phase,
        n_fft=n_fft,
        hop_length=hop,
        win_length=400,
        window=win,
        center=True,
        length=orig_len,
    ).squeeze(0)

    noise = torch.empty_like(y_pur).normal_(mean=0.0, std=noise_std, generator=rng_gen)
    return torch.clamp(y_pur + noise, -1.0, 1.0)


# ---------------------------------------------------------------------------
# Real-FFmpeg Social Codec Round-Trip + xcorr Alignment for BPDA STE
# ---------------------------------------------------------------------------


def run_ffmpeg_social_codec(
    in_wav: Path,
    out_wav: Path,
    codec_profile: str,
    target_sr: int,
    tmp_dir: Path,
    ffmpeg_bin: str,
    tag: str = "bpda",
) -> Path:
    """
    Execute real FFmpeg social-platform audio compression + decode back to mono PCM16 WAV:
      - whatsapp  : libopus -b:a 16k -vbr on -application voip (48 kHz Ogg/Opus)
      - instagram : loudnorm=I=-14:TP=-1.5:LRA=11 + aac -b:a 96k (44.1 kHz M4A)
      - youtube   : loudnorm=I=-14:TP=-1.5:LRA=11 + aac -b:a 128k (48 kHz M4A)
    Note: Explicit `-ar 44100` / `-ar 48000` after `loudnorm` is essential because FFmpeg
    `loudnorm` internally upsamples to 192 kHz, which native AAC rejects without resampling.
    """
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if codec_profile == "whatsapp":
        encoded = tmp_dir / f"{tag}_wa.ogg"
        enc_cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(in_wav),
            "-ac",
            "1",
            "-ar",
            "48000",
            "-c:a",
            "libopus",
            "-b:a",
            "16k",
            "-vbr",
            "on",
            "-application",
            "voip",
            str(encoded),
        ]
    elif codec_profile == "instagram":
        encoded = tmp_dir / f"{tag}_ig.m4a"
        enc_cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(in_wav),
            "-af",
            "loudnorm=I=-14:TP=-1.5:LRA=11",
            "-ac",
            "1",
            "-ar",
            "44100",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            str(encoded),
        ]
    elif codec_profile == "youtube":
        encoded = tmp_dir / f"{tag}_yt.m4a"
        enc_cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(in_wav),
            "-af",
            "loudnorm=I=-14:TP=-1.5:LRA=11",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            str(encoded),
        ]
    else:
        raise ValueError(f"Unsupported codec_profile '{codec_profile}'.")

    subprocess.check_call(enc_cmd)
    if not encoded.exists() or encoded.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg {codec_profile} encode failed to produce output: {encoded}")

    eu.convert_to_wav(encoded, out_wav, sample_rate=target_sr, ffmpeg_bin=ffmpeg_bin)
    return out_wav


def bpda_real_codec_ste(
    x_1d,
    codec_profile: str,
    sr: int,
    tmp_dir: Path,
    ffmpeg_bin: str,
    step_idx: int,
):
    """
    Real-Codec Backward Pass Differentiable Approximation (BPDA):
      1. Export current `x` to temp WAV and pass through real FFmpeg codec (`whatsapp`/`instagram`/`youtube`).
      2. Align decoded `x_codec` to `x` using `eval_utils.align_signals_xcorr()` to remove codec framing delay.
      3. Reconstruct exact length-N phase-aligned tensor `x_codec_aligned` (matching RMS scale if loudnorm
         shifted global loudness so STE residual captures structural codec distortion cleanly).
      4. Return Straight-Through Estimator `x_eff = x + (x_codec_aligned - x).detach()`.
    """
    import numpy as np
    import torch

    x_np = x_1d.detach().cpu().numpy().astype(np.float32)
    n = len(x_np)

    in_wav = tmp_dir / f"bpda_s{step_idx}_in.wav"
    out_wav = tmp_dir / f"bpda_s{step_idx}_out.wav"
    eu.write_wav_pcm16(in_wav, x_np, sr)
    run_ffmpeg_social_codec(
        in_wav=in_wav,
        out_wav=out_wav,
        codec_profile=codec_profile,
        target_sr=sr,
        tmp_dir=tmp_dir,
        ffmpeg_bin=ffmpeg_bin,
        tag=f"bpda_s{step_idx}",
    )
    deg_np, _ = eu.read_wav_float32(out_wav)

    r_al, d_al, lag_ms = eu.align_signals_xcorr(x_np, deg_np, sr=sr, max_shift_ms=80.0)
    lag_samples = int(round((lag_ms * float(sr)) / 1000.0))
    common = len(d_al)

    # Place aligned segment back onto exact length-N indices of x_np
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


# ---------------------------------------------------------------------------
# Surrogate Wrapper & Hybrid BPDA-EOT Optimization (Stage A)
# ---------------------------------------------------------------------------


class WavLMSurrogateV2:
    """Black-box surrogate wrapper around microsoft/wavlm-base-plus-sv."""

    def __init__(self, device: str, dry_run: bool = False, seed: int = 42):
        import torch
        import torch.nn as nn

        self.device = device
        self.dry_run = dry_run
        if dry_run:
            torch.manual_seed(seed)
            conv = nn.Sequential(
                nn.Conv1d(1, 32, kernel_size=401, stride=160, padding=200, bias=False),
                nn.GELU(),
                nn.Conv1d(32, 128, kernel_size=5, stride=2, padding=2, bias=False),
            ).to(device)
            for p in conv.parameters():
                p.requires_grad_(False)
            self.model = conv.eval()
        else:
            from transformers import WavLMForXVector

            print(f"[Stage A] Loading black-box surrogate {SURROGATE_REPO} on {device} ...")
            model = WavLMForXVector.from_pretrained(SURROGATE_REPO)
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            self.model = model.to(device)

    def embed(self, wav_1d):
        import torch
        import torch.nn.functional as F

        mean = wav_1d.mean(dim=-1, keepdim=True)
        var = wav_1d.var(dim=-1, keepdim=True, unbiased=False)
        normed = ((wav_1d - mean) / torch.sqrt(var + 1e-7)).unsqueeze(0)

        if self.dry_run:
            feat = self.model(normed.unsqueeze(1))
            pooled = torch.cat([feat.mean(dim=-1), feat.std(dim=-1, unbiased=False)], dim=-1)
            return F.normalize(pooled, p=2, dim=-1)

        max_len = 16 * eu.SR_ECAPA
        if normed.shape[-1] <= max_len:
            return F.normalize(self.model(input_values=normed).embeddings, p=2, dim=-1)

        chunks = []
        hop = 12 * eu.SR_ECAPA
        for start in range(0, normed.shape[-1], hop):
            seg = normed[:, start : start + max_len]
            if seg.shape[-1] < eu.SR_ECAPA:
                break
            chunks.append(F.normalize(self.model(input_values=seg).embeddings, p=2, dim=-1))
        return F.normalize(torch.stack(chunks, dim=0).mean(dim=0), p=2, dim=-1)


def make_orthogonal_target(orig_emb, seed: int):
    import torch
    import torch.nn.functional as F

    gen = torch.Generator(device=orig_emb.device)
    gen.manual_seed(seed)
    rand_v = torch.randn(orig_emb.shape, generator=gen, device=orig_emb.device, dtype=orig_emb.dtype)
    orth = rand_v - (rand_v * orig_emb).sum(dim=-1, keepdim=True) * orig_emb
    return F.normalize(orth, p=2, dim=-1).detach()


def select_bpda_codec(profile: str, bpda_round_idx: int) -> str:
    if profile in ("whatsapp", "instagram", "youtube"):
        return profile
    rotation = ("whatsapp", "instagram", "youtube")
    return rotation[bpda_round_idx % len(rotation)]


def optimize_social_shield_16k(
    surrogate: WavLMSurrogateV2,
    clean_16k_np,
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
    Run Hybrid Real-Codec BPDA + Purifier-Aware EOT PGD optimization at 16 kHz.
    Returns `(delta_16k_np, diagnostics_dict)`.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    clean = torch.from_numpy(clean_16k_np.astype(np.float32)).to(device)
    speech_env = compute_speech_activity_envelope(clean, sr=eu.SR_ECAPA)
    ms_mel_loss_fn = MultiScaleMelFormantLoss(clean, sr=eu.SR_ECAPA, device=device)

    with torch.no_grad():
        orig_emb = surrogate.embed(clean).detach()
        orth_emb = make_orthogonal_target(orig_emb, seed=seed)

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    init_noise = torch.empty_like(clean).normal_(0.0, 0.20 * eps, generator=rng)
    raw_delta = project_shield_delta(init_noise, speech_env, eps=eps, sr=eu.SR_ECAPA).detach().clone()
    momentum = torch.zeros_like(clean)

    best_delta = raw_delta.clone()
    best_loss = float("inf")
    bpda_codecs_used: List[str] = []
    bpda_lags_ms: List[float] = []
    bpda_round = 0

    for step_idx in range(steps):
        raw_delta.requires_grad_(True)
        delta = project_shield_delta(raw_delta, speech_env, eps=eps, sr=eu.SR_ECAPA)
        adv = torch.clamp(clean + delta, -1.0, 1.0)

        # Branch 1: Every-step differentiable purifier-aware + codec-proxy EOT
        deg_eot = apply_purifier_aware_eot(adv, sr=eu.SR_ECAPA, rng_gen=rng)
        emb_eot = surrogate.embed(deg_eot)
        loss_wavlm_eot = F.cosine_similarity(emb_eot, orig_emb, dim=-1).mean() - 0.40 * F.cosine_similarity(
            emb_eot, orth_emb, dim=-1
        ).mean()
        loss_mel_eot = ms_mel_loss_fn(deg_eot)
        total_loss = loss_wavlm_eot + 0.45 * loss_mel_eot

        # Branch 2: Every `--bpda_every` steps, run real FFmpeg codec round-trip + xcorr STE
        is_bpda_step = (bpda_every > 0) and ((step_idx % bpda_every == 0) or (step_idx == steps - 1))
        if is_bpda_step:
            chosen_codec = select_bpda_codec(profile, bpda_round)
            bpda_round += 1
            adv_bpda, lag_ms = bpda_real_codec_ste(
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
            loss_wavlm_bpda = F.cosine_similarity(emb_bpda, orig_emb, dim=-1).mean() - 0.40 * F.cosine_similarity(
                emb_bpda, orth_emb, dim=-1
            ).mean()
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
            raw_delta = project_shield_delta(updated, speech_env, eps=eps, sr=eu.SR_ECAPA).detach()
            if loss_val < best_loss:
                best_loss = loss_val
                best_delta = raw_delta.clone()

    with torch.no_grad():
        final_delta = project_shield_delta(best_delta, speech_env, eps=eps, sr=eu.SR_ECAPA)
        adv_final = torch.clamp(clean + final_delta, -1.0, 1.0)
        cos_after = float(F.cosine_similarity(surrogate.embed(adv_final), orig_emb, dim=-1).item())

    diag = {
        "wavlm_cos_after": cos_after,
        "bpda_rounds": len(bpda_codecs_used),
        "bpda_codecs": bpda_codecs_used,
        "bpda_lags_ms": bpda_lags_ms,
    }
    return final_delta.detach().cpu().numpy(), diag


# ---------------------------------------------------------------------------
# 24 kHz Export, Exact Equal-SNR Noise Control, & Lossless Video Remuxer
# ---------------------------------------------------------------------------


def pcm16_quantize_sim(audio_np):
    import numpy as np

    clipped = np.clip(np.asarray(audio_np, dtype=np.float32), -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype(np.int16)
    return pcm16.astype(np.float32) / 32768.0


def compute_exact_snr_db(clean_np, test_np) -> float:
    import numpy as np

    c = np.asarray(clean_np, dtype=np.float64).squeeze()
    t = np.asarray(test_np, dtype=np.float64).squeeze()
    n = min(len(c), len(t))
    sig_p = float(np.sum(c[:n] ** 2)) + 1e-12
    err_p = float(np.sum((t[:n] - c[:n]) ** 2)) + 1e-12
    return 10.0 * math.log10(sig_p / err_p)


def upsample_delta_16k_to_24k(delta_16k_np, target_len: int) -> "np.ndarray":
    import numpy as np
    from scipy.signal import resample_poly

    g = math.gcd(eu.SR_ECAPA, eu.SR_F5)
    up = resample_poly(delta_16k_np, eu.SR_F5 // g, eu.SR_ECAPA // g).astype(np.float32)
    if len(up) < target_len:
        up = np.pad(up, (0, target_len - len(up)))
    elif len(up) > target_len:
        up = up[:target_len]
    return up


def synthesize_equal_snr_control(clean_24k_np, target_snr_db: float, seed: int) -> Tuple["np.ndarray", float]:
    """Binary-search calibrated speech-shaped pink mid-band random noise control (<= 0.1 dB)."""
    import numpy as np
    import torch

    clean_q = pcm16_quantize_sim(clean_24k_np)
    n = len(clean_q)
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n).astype(np.float32)

    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(eu.SR_F5))
    pink_tilt = 1.0 / np.sqrt(np.maximum(freqs, 50.0))
    band = ((freqs >= 300.0) & (freqs <= 3400.0)).astype(np.float32)
    shaped = np.fft.irfft(spec * pink_tilt * band, n=n).astype(np.float32)

    with torch.no_grad():
        env = compute_speech_activity_envelope(torch.from_numpy(clean_q), sr=eu.SR_F5).numpy()
    noise_u = shaped * env
    noise_u = noise_u / (float(np.sqrt(np.mean(noise_u ** 2))) + 1e-12)

    clean_rms = float(np.sqrt(np.mean(clean_q ** 2)) + 1e-12)
    init_scale = clean_rms / (10.0 ** (target_snr_db / 20.0))
    low_s, high_s = 0.0, max(init_scale * 8.0, 1e-4)
    best_wav = clean_q
    best_snr = target_snr_db
    best_err = float("inf")

    for _ in range(36):
        mid_s = 0.5 * (low_s + high_s)
        cand_q = pcm16_quantize_sim(np.clip(clean_q + mid_s * noise_u, -1.0, 1.0))
        cand_snr = compute_exact_snr_db(clean_q, cand_q)
        err = abs(cand_snr - target_snr_db)
        if err < best_err:
            best_err = err
            best_snr = cand_snr
            best_wav = cand_q
        if cand_snr > target_snr_db:
            low_s = mid_s
        else:
            high_s = mid_s

    return best_wav, best_snr


def remux_protected_video(
    video_in: Path,
    protected_audio_wav: Path,
    video_out: Path,
    ffmpeg_bin: str,
) -> Path:
    """
    Losslessly copy original video stream (`-c:v copy`) while replacing audio track
    with high-bitrate AAC (`-c:a aac -b:a 192k`) into `<stem>_protected.mp4`.
    """
    video_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video_in),
        "-i",
        str(protected_audio_wav),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(video_out),
    ]
    subprocess.check_call(cmd)
    if not video_out.exists() or video_out.stat().st_size == 0:
        raise RuntimeError(f"Lossless video remux failed to create {video_out}")
    return video_out


def verify_video_remux_dry_run(tmp_dir: Path, ffmpeg_bin: str) -> None:
    """Self-test lossless `-c:v copy` MP4 remuxing on a synthetic 2-second test video."""
    import numpy as np

    synth_wav = tmp_dir / "vid_test_audio.wav"
    t = np.linspace(0.0, 2.0, 2 * eu.SR_F5, endpoint=False, dtype=np.float32)
    tone = 0.25 * np.sin(2.0 * math.pi * 440.0 * t)
    eu.write_wav_pcm16(synth_wav, tone, eu.SR_F5)

    src_mp4 = tmp_dir / "vid_test_in.mp4"
    subprocess.check_call(
        [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:r=15:d=2",
            "-i",
            str(synth_wav),
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            str(src_mp4),
        ]
    )
    out_mp4 = tmp_dir / "vid_test_protected.mp4"
    remux_protected_video(src_mp4, synth_wav, out_mp4, ffmpeg_bin)
    meta = eu.probe_audio_metadata(out_mp4)
    if meta.get("codec") != "aac":
        raise AssertionError(f"Video remux dry-run audio codec mismatch: {meta}")
    print(f"[DRY RUN] Creator video remux self-test passed (`-c:v copy -c:a aac -b:a 192k` -> {out_mp4.name}).")


# ---------------------------------------------------------------------------
# Stage B & Stage C: Multi-Platform Held-Out Evaluation (`--eval_platforms`)
# ---------------------------------------------------------------------------


def run_multi_platform_evaluation(
    shield_records: List[Dict[str, Any]],
    output_dir: Path,
    tmp_dir: Path,
    ffmpeg_bin: str,
    gen_text: str,
    nfe_step: int,
    device: str,
) -> List[Dict[str, Any]]:
    """
    Sequentially evaluate shielded vs Equal-SNR noise control across Clean, WhatsApp_Opus_16k,
    Instagram_AAC_96k, and YouTube_AAC_128k using held-out F5-TTS (Stage B) and ECAPA-TDNN (Stage C).
    """
    plat_dir = output_dir / "platform_audio"
    clones_dir = output_dir / "platform_clones"
    plat_dir.mkdir(parents=True, exist_ok=True)
    clones_dir.mkdir(parents=True, exist_ok=True)

    # 1. Prepare platform-transcoded WAVs for shielded & noise_ctrl
    eval_jobs: List[Dict[str, Any]] = []
    for rec in shield_records:
        spk = rec["speaker"]
        stem = rec["stem"]
        orig_wav: Path = rec["orig_wav"]
        orig_arr, _ = eu.read_wav_float32(orig_wav)

        for plat_label, codec_key in PLATFORM_SPECS:
            if codec_key is None:
                sh_plat = rec["shield_wav"]
                ns_plat = rec["noise_wav"]
            else:
                sh_plat = plat_dir / f"{stem}_shielded_{plat_label}.wav"
                ns_plat = plat_dir / f"{stem}_noise_ctrl_{plat_label}.wav"
                run_ffmpeg_social_codec(
                    rec["shield_wav"], sh_plat, codec_key, eu.SR_F5, tmp_dir, ffmpeg_bin, tag=f"{stem}_sh_{codec_key}"
                )
                run_ffmpeg_social_codec(
                    rec["noise_wav"], ns_plat, codec_key, eu.SR_F5, tmp_dir, ffmpeg_bin, tag=f"{stem}_ns_{codec_key}"
                )

            sh_arr, _ = eu.read_wav_float32(sh_plat)
            qual = eu.compute_audio_quality(orig_arr, sh_arr, sr=eu.SR_F5)
            eval_jobs.append(
                {
                    "speaker": spk,
                    "stem": stem,
                    "ref_text": rec["ref_text"],
                    "platform": plat_label,
                    "channel_type": "DIRECT_CLEAN" if codec_key is None else f"SIMULATED_{plat_label.upper()}",
                    "orig_wav": orig_wav,
                    "shield_plat_wav": sh_plat,
                    "noise_plat_wav": ns_plat,
                    "aligned_snr_db": qual["snr_db"],
                    "aligned_stoi": qual["stoi"],
                    "aligned_lag_ms": qual["lag_ms"],
                    "shield_clean_snr_db": rec["snr_db"],
                    "noise_clean_snr_db": rec["noise_snr_db"],
                }
            )

    # 2. Stage B: Held-Out F5-TTS Cloner ALONE in VRAM
    print(f"\n=== Stage B: Held-Out F5-TTS Cloning Across 4 Platforms (nfe_step={nfe_step}) ===")
    tts = eu.load_f5tts_cloner(device=device)
    orig_clone_map: Dict[str, Path] = {}

    for rec in shield_records:
        spk = rec["speaker"]
        stem = rec["stem"]
        c_orig = clones_dir / f"{stem}_orig_Clean_clone.wav"
        print(f"[F5-TTS] Clean anchor clone ({spk}) -> {c_orig.name}")
        eu.clone_with_f5tts(tts, rec["orig_wav"], c_orig, gen_text, rec["ref_text"], nfe_step)
        orig_clone_map[stem] = c_orig

    for job in eval_jobs:
        stem = job["stem"]
        plat = job["platform"]
        c_sh = clones_dir / f"{stem}_shielded_{plat}_clone.wav"
        c_ns = clones_dir / f"{stem}_noise_ctrl_{plat}_clone.wav"
        print(f"[F5-TTS] Platform='{plat}' | Speaker='{job['speaker']}' -> shield & noise_ctrl clones")
        eu.clone_with_f5tts(tts, job["shield_plat_wav"], c_sh, gen_text, job["ref_text"], nfe_step)
        eu.clone_with_f5tts(tts, job["noise_plat_wav"], c_ns, gen_text, job["ref_text"], nfe_step)
        job["clone_shield_wav"] = c_sh
        job["clone_noise_wav"] = c_ns

    del tts
    eu.free_vram(stage_label="Social Shield v2 Stage B (F5-TTS)")

    # 3. Stage C: Held-Out ECAPA-TDNN Verifier ALONE in VRAM
    print("\n=== Stage C: Held-Out ECAPA-TDNN Speaker Verification ===")
    classifier = eu.load_ecapa_verifier(device=device)
    orig_emb_map: Dict[str, Any] = {}
    sim_orig_map: Dict[str, float] = {}

    for rec in shield_records:
        stem = rec["stem"]
        o_emb = eu.extract_ecapa_embedding(classifier, rec["orig_wav"], tmp_dir, ffmpeg_bin, device)
        c_emb = eu.extract_ecapa_embedding(classifier, orig_clone_map[stem], tmp_dir, ffmpeg_bin, device)
        orig_emb_map[stem] = o_emb
        sim_orig_map[stem] = eu.ecapa_cosine(o_emb, c_emb)

    result_rows: List[Dict[str, Any]] = []
    for job in eval_jobs:
        stem = job["stem"]
        o_emb = orig_emb_map[stem]
        sim_orig = sim_orig_map[stem]
        sh_emb = eu.extract_ecapa_embedding(classifier, job["clone_shield_wav"], tmp_dir, ffmpeg_bin, device)
        ns_emb = eu.extract_ecapa_embedding(classifier, job["clone_noise_wav"], tmp_dir, ffmpeg_bin, device)

        sim_shield = eu.ecapa_cosine(o_emb, sh_emb)
        sim_noise = eu.ecapa_cosine(o_emb, ns_emb)
        drop_shield = sim_orig - sim_shield
        drop_noise = sim_orig - sim_noise
        net_gain = drop_shield - drop_noise

        result_rows.append(
            {
                "speaker": job["speaker"],
                "platform": job["platform"],
                "channel_type": job["channel_type"],
                "shield_clean_snr_db": round(float(job["shield_clean_snr_db"]), 3),
                "noise_clean_snr_db": round(float(job["noise_clean_snr_db"]), 3),
                "aligned_snr_vs_orig_db": round(float(job["aligned_snr_db"]), 3)
                if job["aligned_snr_db"] is not None
                else "",
                "aligned_stoi_vs_orig": round(float(job["aligned_stoi"]), 4)
                if job["aligned_stoi"] is not None
                else "",
                "aligned_lag_ms": round(float(job["aligned_lag_ms"]), 3)
                if job["aligned_lag_ms"] is not None
                else "",
                "sim_orig": round(sim_orig, 5),
                "sim_noise_ctrl": round(sim_noise, 5),
                "sim_shield": round(sim_shield, 5),
                "drop_noise_ctrl": round(drop_noise, 5),
                "drop_shield": round(drop_shield, 5),
                "net_adv_gain": round(net_gain, 5),
            }
        )

    del classifier
    eu.free_vram(stage_label="Social Shield v2 Stage C (ECAPA-TDNN)")
    return result_rows


def print_platform_summary_and_verdict(rows: List[Dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    by_plat: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_plat.setdefault(str(r["platform"]), []).append(r)

    table_rows: List[List[str]] = []
    plat_Stats: Dict[str, Tuple[float, float, Optional[float]]] = {}

    for plat_label, _ in PLATFORM_SPECS:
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
        plat_Stats[plat_label] = (m_drop, m_net, m_stoi)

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
        title="=== Social Shield v2 Multi-Platform Survival Table (Held-Out F5-TTS + ECAPA-TDNN) ===",
        headers=["platform", "N", "sim_orig", "sim_noise", "sim_shield", "drop_shield", "net_gain", "STOI"],
        rows=table_rows,
        left_align_cols=1,
    )
    print(f"Saved Platform CSV    : {csv_path.resolve()}")

    clean_drop, clean_net, clean_stoi = plat_Stats.get("Clean", (0.0, 0.0, None))
    social_keys = [k for k in ("WhatsApp_Opus_16k", "Instagram_AAC_96k", "YouTube_AAC_128k") if k in plat_Stats]
    min_social_drop = min((plat_Stats[k][0] for k in social_keys), default=0.0)
    min_social_net = min((plat_Stats[k][1] for k in social_keys), default=0.0)

    stoi_ok = (clean_stoi is not None) and (clean_stoi >= 0.85)
    clean_ok = clean_net >= 0.08
    social_ok = (min_social_drop >= 0.08) and (min_social_net >= 0.05)

    print("\n============= SOCIAL SHIELD V2 HONEST VERDICT =============")
    print("  Channel Note : PRELIMINARY FOR WHATSAPP (FFmpeg libopus/AAC transcode — verify real mobile app in Gate 3)")
    print(f"  Clean Direct : drop={clean_drop:+.4f} | net_gain={clean_net:+.4f} | STOI={eu.format_metric(clean_stoi)}")
    print(f"  Worst Social : min_drop={min_social_drop:+.4f} (target >= +0.08) | min_net_gain={min_social_net:+.4f} (target >= +0.05)")
    if stoi_ok and clean_ok and social_ok:
        print("  VERDICT      : PASS (Survived Clean + Opus 16k + IG AAC 96k + YT AAC 128k)")
    else:
        print("  VERDICT      : WEAK / TUNE NEEDED")
        if not stoi_ok:
            print("  Diagnostic   -> Clean STOI < 0.85 (or pystoi missing); reduce --eps (e.g. 0.015).")
        if not clean_ok or not social_ok:
            print("  Diagnostic   -> Codec or transfer attenuation observed; test --steps 80 --bpda_every 6.")
    print("===========================================================")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    args = parse_args()
    eu.apply_compat_shims()
    eu.seed_everything(args.seed)

    import numpy as np
    import torch

    ffmpeg_bin = eu.find_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg binary is required for Social Shield v2 BPDA codecs & video remuxing.")

    device = "cuda" if (torch.cuda.is_available() and not args.dry_run) else "cpu"
    targets = discover_targets(args.input, args.input_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    wa_ready_dir = args.output_dir / "whatsapp_ready"
    wa_ready_dir.mkdir(parents=True, exist_ok=True)

    effective_steps = 3 if args.dry_run else args.steps
    effective_bpda = 1 if args.dry_run else args.bpda_every

    print("=== VaxMedia Social Shield v2 (Hybrid Real-Codec BPDA + Purifier-Aware EOT) ===")
    print(f"Device       : {device} | Dry-run: {args.dry_run} | Profile: {args.profile}")
    print(f"Hyperparams  : eps={args.eps}, steps={effective_steps}, lr={args.lr}, bpda_every={effective_bpda}")
    print(f"Targets      : {len(targets)} file(s) -> {', '.join(p.name for _, p, _ in targets)}")

    shield_records: List[Dict[str, Any]] = []
    protected_videos: List[Path] = []

    with tempfile.TemporaryDirectory(prefix="vax_social_v2_") as tmp_str:
        tmp_dir = Path(tmp_str)

        if args.dry_run:
            verify_video_remux_dry_run(tmp_dir=tmp_dir, ffmpeg_bin=ffmpeg_bin)

        # =====================================================================
        # STAGE A: Black-Box Surrogate ONLY (WavLM) -> Shield + Equal-SNR + Video Remux
        # =====================================================================
        surrogate = WavLMSurrogateV2(device=device, dry_run=args.dry_run, seed=args.seed)

        for idx, (spk, src_path, is_video) in enumerate(targets):
            stem = src_path.stem
            w16 = eu.convert_to_wav(src_path, tmp_dir / f"{stem}_16k.wav", eu.SR_ECAPA, ffmpeg_bin)
            w24 = eu.convert_to_wav(src_path, tmp_dir / f"{stem}_24k.wav", eu.SR_F5, ffmpeg_bin)

            clean_16k, _ = eu.read_wav_float32(w16)
            clean_24k, _ = eu.read_wav_float32(w24)
            clean_24k_q = pcm16_quantize_sim(clean_24k)

            t0 = time.perf_counter()
            delta_16k, diag = optimize_social_shield_16k(
                surrogate=surrogate,
                clean_16k_np=clean_16k,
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

            delta_24k = upsample_delta_16k_to_24k(delta_16k, target_len=len(clean_24k_q))
            shield_24k_q = pcm16_quantize_sim(np.clip(clean_24k_q + delta_24k, -1.0, 1.0))

            target_snr = compute_exact_snr_db(clean_24k_q, shield_24k_q)
            noise_24k_q, _ = synthesize_equal_snr_control(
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
            snr_sh = compute_exact_snr_db(d_orig, d_sh)
            snr_ns = compute_exact_snr_db(d_orig, d_ns)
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
                remux_protected_video(src_path, shield_out, vid_out, ffmpeg_bin)
                protected_videos.append(vid_out)
                print(f"  [Video Remux] Saved creator-ready video -> {vid_out.name}")

            qual_clean = eu.compute_audio_quality(d_orig, d_sh, sr=eu.SR_F5)
            print(
                f"  [{spk}] {src_path.name} -> SNR={snr_sh:.2f} dB (ctrl={snr_ns:.2f} dB, diff={snr_diff:.4f} dB) | "
                f"STOI={eu.format_metric(qual_clean['stoi'])} | BPDA={diag['bpda_codecs']} (lags={diag['bpda_lags_ms']} ms) | "
                f"{gen_sec:.2f}s"
            )

            shield_records.append(
                {
                    "speaker": spk,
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

        del surrogate
        eu.free_vram(stage_label="Social Shield v2 Stage A (WavLM Surrogate)")

        # =====================================================================
        # STAGE B & C: Optional Multi-Platform Benchmark (`--eval_platforms`)
        # =====================================================================
        eval_rows: List[Dict[str, Any]] = []
        if args.eval_platforms and not args.dry_run:
            eval_rows = run_multi_platform_evaluation(
                shield_records=shield_records,
                output_dir=args.output_dir,
                tmp_dir=tmp_dir,
                ffmpeg_bin=ffmpeg_bin,
                gen_text=args.gen_text,
                nfe_step=args.nfe_step,
                device=device,
            )
            print_platform_summary_and_verdict(
                rows=eval_rows,
                csv_path=args.output_dir / "social_v2_results.csv",
            )
        elif args.dry_run:
            max_diff = max(float(r["snr_diff_db"]) for r in shield_records)
            codecs_seen = sorted({c for r in shield_records for c in r["bpda_codecs"]})
            print(
                f"\n[DRY RUN] Real FFmpeg BPDA codecs verified: {codecs_seen} | "
                f"Max |SNR_shield - SNR_noise| = {max_diff:.4f} dB (<= 0.1000 dB) -> PASS"
            )

    manifest_out = eu.write_run_manifest(
        output_dir=args.output_dir,
        script_name="phase0/social_shield_v2.py",
        args_dict=vars(args),
        extra={
            "profile": args.profile,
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
