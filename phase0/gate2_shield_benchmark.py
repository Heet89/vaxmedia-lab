#!/usr/bin/env python3
"""
Phase 0 — Gate 2: VaxMedia Psychoacoustic & Compression-Aware Black-Box Voice Shield Benchmark.

Research & Engineering Design:
  1. Colab & T4 15 GB VRAM Safety:
     - Forces os.environ["MPLBACKEND"] = "Agg" before any imports.
     - Strict 2-Stage (3-phase isolated) GPU execution so only ONE model resides in VRAM at a time:
         Stage A   : Surrogate only (microsoft/wavlm-base-plus-sv) -> generate shielded + equal-SNR
                     noise-control WAVs -> del model, gc.collect(), torch.cuda.empty_cache().
         Stage B.1 : Held-out Cloner only (F5-TTS F5TTS_v1_Base, same invocation as run_test.py) ->
                     synthesize clone_orig, clone_noise, clone_shield -> free VRAM.
         Stage B.2 : Held-out Verifier only (speechbrain/spkrec-ecapa-voxceleb) -> score cosine
                     similarities against clean original speaker voice.
  2. Zero White-Box Cheating:
     - PGD optimization uses ONLY microsoft/wavlm-base-plus-sv embeddings + a pure-PyTorch
       differentiable log-Mel spectrogram timbre divergence loss.
     - F5-TTS and ECAPA-TDNN are strictly held out for downstream black-box evaluation.
  3. Psychoacoustic & Compression-Aware PGD:
     - Differentiable FFT bandpass mask (300 Hz - 3,400 Hz) with smooth raised-cosine edges.
     - Short-time RMS speech-activity envelope masking to eliminate hiss in silent pauses.
     - EOT (Expectation Over Transformation) per step: random low-pass (3.4 - 7.0 kHz),
       tiny Gaussian noise, random gain (0.85 - 1.15), and micro frame-alignment jitter.
  4. Exact Equal-Loudness (Same-SNR) Random Noise Control:
     - Matches realized SNR (dB) of each shielded clip within < 0.1 dB using speech-shaped
       pink mid-band random noise, and exports WhatsApp-ready copies to gate2_whatsapp_ready/.
"""

from __future__ import annotations

import os

# Must be set unconditionally BEFORE importing matplotlib / f5_tts / torch / transformers
os.environ["MPLBACKEND"] = "Agg"

import argparse
import csv
import gc
import inspect
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

AUDIO_EXTENSIONS = {".ogg", ".wav", ".opus", ".flac", ".mp3", ".m4a"}
SR_WAVLM = 16000
SR_EXPORT = 24000
SURROGATE_REPO = "microsoft/wavlm-base-plus-sv"
ECAPA_CACHE_DIR = Path("pretrained_models") / "spkrec-ecapa-voxceleb"

# Proven benchmark prompt from run_test.py
DEFAULT_BENCHMARK_TEXT = (
    "Hello! This is a voice cloning and speaker verification test. "
    "Please listen carefully and check how natural the accent and tone sound."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 0 Gate 2: Psychoacoustic Black-Box Voice Shield Benchmark (WavLM -> F5-TTS + ECAPA-TDNN)."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("data"),
        help="Input directory containing clean speaker .ogg / .wav clips.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs") / "gate2",
        help="Output directory for shielded audio, clones, gate2_whatsapp_ready/, and gate2_results.csv.",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=0.015,
        help="L-infinity perturbation budget in [-1, 1] waveform scale (default: 0.015).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=60,
        help="Number of EOT-PGD optimization steps per speaker clip (default: 60).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.002,
        help="PGD step size / learning rate per iteration (default: 0.002).",
    )
    parser.add_argument(
        "--nfe_step",
        type=int,
        default=32,
        help="F5-TTS flow-matching NFE steps (default: 32, HQ option: 64).",
    )
    parser.add_argument(
        "--eot_samples",
        type=int,
        default=2,
        help="Number of Monte-Carlo EOT degradation draws accumulated per PGD step (default: 2).",
    )
    parser.add_argument(
        "--gen_text",
        type=str,
        default=DEFAULT_BENCHMARK_TEXT,
        help="Target text synthesized by held-out F5-TTS cloner.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible PGD & noise controls (default: 42).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Verify CLI, DSP masks, EOT proxy, and <=0.1 dB SNR-matching math on CPU without model downloads.",
    )
    return parser.parse_args()


def apply_compat_shims() -> None:
    """Apply non-invasive runtime shims for torchaudio, torchcodec, and huggingface_hub."""
    try:
        import numpy as np
        import soundfile as sf
        import torch
        import torchaudio

        if not hasattr(torchaudio, "list_audio_backends"):
            torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]

        orig_ta_load = torchaudio.load
        if not getattr(orig_ta_load, "_vax_shimmed", False):

            def _safe_torchaudio_load(uri, *args, **kwargs):
                try:
                    return orig_ta_load(uri, *args, **kwargs)
                except RuntimeError as exc:
                    if "torchcodec" not in str(exc).lower() and "backend" not in str(exc).lower():
                        raise
                    data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
                    tensor = torch.from_numpy(np.ascontiguousarray(data.T))
                    return tensor, sr

            _safe_torchaudio_load._vax_shimmed = True  # type: ignore[attr-defined]
            torchaudio.load = _safe_torchaudio_load  # type: ignore[assignment]
    except Exception:
        pass

    try:
        import huggingface_hub

        orig_dl = huggingface_hub.hf_hub_download
        if "use_auth_token" not in inspect.signature(orig_dl).parameters:

            def _compat_hf_hub_download(*args, **kwargs):
                if "use_auth_token" in kwargs:
                    token_val = kwargs.pop("use_auth_token")
                    kwargs.setdefault("token", token_val)
                return orig_dl(*args, **kwargs)

            huggingface_hub.hf_hub_download = _compat_hf_hub_download  # type: ignore[assignment]
    except Exception:
        pass


def purge_vram(stage_label: str) -> None:
    """Force garbage collection and release cached CUDA allocations between stages."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
        alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        reserv_mb = torch.cuda.memory_reserved() / (1024 ** 2)
        print(f"[VRAM] After {stage_label} teardown -> allocated={alloc_mb:.1f} MB | reserved={reserv_mb:.1f} MB")
    else:
        print(f"[MEM]  After {stage_label} teardown -> garbage collected (CPU mode)")


def find_ffmpeg() -> Optional[str]:
    """Locate ffmpeg binary from PATH or imageio-ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def write_wav_pcm16(path: Path, audio_1d, sample_rate: int) -> None:
    """Save 1D float32 waveform in [-1, 1] with deterministic int16 PCM quantization."""
    import numpy as np
    from scipy.io import wavfile

    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio_1d, dtype=np.float32).squeeze(), -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype(np.int16)
    wavfile.write(str(path), sample_rate, pcm16)


def read_wav_float32(wav_path: Path) -> Tuple["np.ndarray", int]:
    """Read mono WAV into 1D float32 numpy array in [-1, 1]."""
    import numpy as np
    from scipy.io import wavfile

    sr, data = wavfile.read(str(wav_path))
    if data.dtype == np.int16:
        arr = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        arr = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        arr = (data.astype(np.float32) - 128.0) / 128.0
    else:
        arr = data.astype(np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return arr, sr


def convert_to_wav(src: Path, dst: Path, sample_rate: int, ffmpeg_bin: Optional[str]) -> Path:
    """Convert any input audio (.ogg/.wav/...) to mono 16-bit PCM WAV at requested sample_rate."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if ffmpeg_bin:
        subprocess.check_call(
            [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(src),
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-acodec",
                "pcm_s16le",
                str(dst),
            ]
        )
        return dst

    import numpy as np
    from scipy.signal import resample_poly

    try:
        import soundfile as sf

        audio, sr = sf.read(str(src), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
    except ImportError:
        audio, sr = read_wav_float32(src)

    if sr != sample_rate:
        g = math.gcd(sr, sample_rate)
        audio = resample_poly(audio, sample_rate // g, sr // g).astype(np.float32)
    write_wav_pcm16(dst, audio, sample_rate)
    return dst


def discover_audio_files(input_dir: Path, output_dir: Path) -> List[Tuple[str, Path]]:
    """Discover clean reference audio files in input_dir, skipping generated outputs."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir.resolve()}")

    _ = output_dir
    skip_markers = (
        "_shielded",
        "_noise_ctrl",
        "_clone_",
        "_orig",
        "_indic_cloned",
        "_cloned_",
        "_synthetic_dryrun",
    )
    items: List[Tuple[str, Path]] = []
    for path in sorted(input_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        if any(m in path.stem.lower() for m in skip_markers):
            continue
        speaker = path.stem.split("_")[0].lower()
        items.append((speaker, path))
    return items


def read_sidecar_transcript(audio_path: Path) -> str:
    """Load optional sidecar transcript data/<stem>.txt if present."""
    txt_path = audio_path.with_suffix(".txt")
    if txt_path.exists():
        return txt_path.read_text(encoding="utf-8").strip()
    return ""


# ---------------------------------------------------------------------------
# Differentiable Psychoacoustic & Compression-Aware DSP Primitives (PyTorch)
# ---------------------------------------------------------------------------


def build_bandpass_mask(
    num_samples: int,
    sr: int,
    f_low: float,
    f_high: float,
    roll_hz: float,
    device: str,
):
    """Build smooth raised-cosine rFFT frequency mask for [f_low, f_high] Hz."""
    import torch

    freqs = torch.fft.rfftfreq(num_samples, d=1.0 / float(sr), device=device)
    mask = torch.ones_like(freqs)

    if f_low > 0.0:
        low_edge = torch.clamp((freqs - (f_low - roll_hz)) / max(roll_hz, 1.0), 0.0, 1.0)
        mask = mask * (0.5 - 0.5 * torch.cos(math.pi * low_edge))

    high_edge = torch.clamp(((f_high + roll_hz) - freqs) / max(roll_hz, 1.0), 0.0, 1.0)
    mask = mask * (0.5 - 0.5 * torch.cos(math.pi * high_edge))
    return mask


def fft_bandpass(waveform_1d, sr: int, f_low: float = 300.0, f_high: float = 3400.0, roll_hz: float = 60.0):
    """Differentiable zero-phase FFT bandpass filter on [N] or [B, N] tensor."""
    import torch

    n = waveform_1d.shape[-1]
    spec = torch.fft.rfft(waveform_1d, n=n, dim=-1)
    mask = build_bandpass_mask(n, sr=sr, f_low=f_low, f_high=f_high, roll_hz=roll_hz, device=waveform_1d.device)
    return torch.fft.irfft(spec * mask, n=n, dim=-1)


def fft_lowpass(waveform_1d, sr: int, cutoff_hz: float, roll_hz: float = 120.0):
    """Differentiable smooth low-pass filter simulating telephony / Opus bandwidth ceiling."""
    return fft_bandpass(waveform_1d, sr=sr, f_low=0.0, f_high=cutoff_hz, roll_hz=roll_hz)


def compute_speech_activity_envelope(clean_1d, sr: int = SR_WAVLM):
    """
    Compute smooth [0, 1] short-time RMS speech-activity mask so silent pauses
    receive near-zero perturbation (preventing audible background hiss).
    """
    import torch
    import torch.nn.functional as F

    win = int(0.025 * sr)  # 25 ms
    hop = int(0.010 * sr)  # 10 ms
    x_sq = clean_1d.unsqueeze(0).unsqueeze(0) ** 2  # [1, 1, N]
    kernel = torch.ones((1, 1, win), device=clean_1d.device, dtype=clean_1d.dtype) / float(win)
    pad = win // 2
    rms_frames = torch.sqrt(F.conv1d(F.pad(x_sq, (pad, pad)), kernel, stride=hop) + 1e-10)  # [1, 1, T]
    rms_up = F.interpolate(rms_frames, size=clean_1d.shape[-1], mode="linear", align_corners=False).squeeze()

    p95 = torch.quantile(rms_up.detach(), 0.95).clamp(min=1e-4)
    norm_env = torch.clamp(rms_up / p95, 0.0, 1.0)
    # Soft noise-gate below 8% of 95th-percentile RMS, smooth power curve on active voiced regions
    gated_env = torch.where(norm_env > 0.08, torch.pow(norm_env, 0.65), norm_env * 0.10)
    return torch.clamp(gated_env, 0.0, 1.0).detach()


def project_shield_delta(raw_delta, speech_env, eps: float, sr: int = SR_WAVLM):
    """
    Project unconstrained learnable tensor into:
      1. Psychoacoustic mid-band (300 - 3,400 Hz)
      2. Speech-activity proportional amplitude envelope
      3. Strict L-infinity bound [-eps, +eps]
    """
    import torch

    bp = fft_bandpass(raw_delta, sr=sr, f_low=300.0, f_high=3400.0, roll_hz=60.0)
    local_bound = eps * speech_env
    masked = torch.clamp(bp, -local_bound, local_bound)
    # Second bandpass removes any out-of-band harmonics created by time-domain clamping
    clean_bp = fft_bandpass(masked, sr=sr, f_low=300.0, f_high=3400.0, roll_hz=60.0)
    return torch.clamp(clean_bp, -eps, eps)


def apply_eot_degradation(wav_1d, sr: int, rng_gen) -> "torch.Tensor":
    """
    Differentiable EOT compression proxy per PGD step:
      - Random gain in [0.85, 1.15]
      - Random frame-alignment micro-shift (+/- 80 samples)
      - Random low-pass cutoff in [3,400 Hz, 7,000 Hz]
      - Tiny Gaussian codec-quantization floor noise
    """
    import torch

    u = torch.rand(4, generator=rng_gen, device=wav_1d.device, dtype=wav_1d.dtype)
    gain = 0.85 + 0.30 * float(u[0].item())
    cutoff_hz = 3400.0 + 3600.0 * float(u[1].item())
    noise_std = 0.0004 + 0.0014 * float(u[2].item())
    shift = int((float(u[3].item()) * 2.0 - 1.0) * 80)

    y = wav_1d * gain
    if shift != 0:
        y = torch.roll(y, shifts=shift, dims=-1)
    y = fft_lowpass(y, sr=sr, cutoff_hz=cutoff_hz, roll_hz=120.0)
    noise = torch.empty_like(y).normal_(mean=0.0, std=noise_std, generator=rng_gen)
    return torch.clamp(y + noise, -1.0, 1.0)


def build_mel_filterbank(
    sr: int = SR_WAVLM,
    n_fft: int = 512,
    n_mels: int = 64,
    f_min: float = 250.0,
    f_max: float = 3600.0,
    device: str = "cpu",
):
    """Pure-PyTorch triangular Mel filterbank matrix focused on speech formants."""
    import torch

    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    m_min = hz_to_mel(f_min)
    m_max = hz_to_mel(f_max)
    m_pts = torch.linspace(m_min, m_max, n_mels + 2, device=device)
    hz_pts = mel_to_hz(m_pts)
    fft_freqs = torch.linspace(0.0, sr / 2.0, n_fft // 2 + 1, device=device)

    fb = torch.zeros((n_mels, n_fft // 2 + 1), device=device)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - left) / torch.clamp(center - left, min=1e-5)
        down = (right - fft_freqs) / torch.clamp(right - center, min=1e-5)
        fb[m] = torch.clamp(torch.minimum(up, down), min=0.0)
    fb = fb / torch.clamp(fb.sum(dim=-1, keepdim=True), min=1e-8)
    return fb


def differentiable_log_mel(wav_1d, mel_fb, hann_win, n_fft: int = 512, hop: int = 160):
    """Compute differentiable log-Mel spectrogram [n_mels, T] from 1D waveform."""
    import torch

    stft = torch.stft(
        wav_1d.unsqueeze(0),
        n_fft=n_fft,
        hop_length=hop,
        win_length=hann_win.numel(),
        window=hann_win,
        center=True,
        return_complex=True,
    )
    power = stft.abs().squeeze(0) ** 2  # [F, T]
    mel = torch.matmul(mel_fb, power)  # [M, T]
    return torch.log(torch.clamp(mel, min=1e-7))


def log_mel_divergence_loss(adv_1d, clean_log_mel, clean_mel_mean, clean_mel_std, mel_fb, hann_win):
    """
    Differentiable acoustic timbre divergence loss in log-Mel space.
    Minimizing this term reduces cosine similarity of both frame-level formant trajectories
    and utterance-level speaker Mel mean/std statistics (directly targeting Mel-conditioned cloners).
    """
    import torch.nn.functional as F

    adv_mel = differentiable_log_mel(adv_1d, mel_fb, hann_win)
    adv_mean = adv_mel.mean(dim=-1)
    adv_std = adv_mel.std(dim=-1, unbiased=False) + 1e-6

    # Frame-wise centered Mel cosine similarity (formant trajectory correlation)
    c_centered = clean_log_mel - clean_mel_mean.unsqueeze(-1)
    a_centered = adv_mel - adv_mean.unsqueeze(-1)
    frame_cos = F.cosine_similarity(a_centered, c_centered, dim=0).mean()

    # Utterance-pooled speaker timbre statistics similarity
    stat_cos = 0.5 * (
        F.cosine_similarity(adv_mean.unsqueeze(0), clean_mel_mean.unsqueeze(0)).squeeze()
        + F.cosine_similarity(adv_std.unsqueeze(0), clean_mel_std.unsqueeze(0)).squeeze()
    )
    return 0.5 * frame_cos + 0.5 * stat_cos


# ---------------------------------------------------------------------------
# Surrogate Wrapper (Stage A: WavLM-base-plus-sv ONLY)
# ---------------------------------------------------------------------------


class WavLMSurrogate:
    """Differentiable wrapper around microsoft/wavlm-base-plus-sv (strictly black-box to ECAPA & F5-TTS)."""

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

            print(f"[Stage A] Loading surrogate {SURROGATE_REPO} on {device} ...")
            model = WavLMForXVector.from_pretrained(SURROGATE_REPO)
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            self.model = model.to(device)

    def embed(self, wav_1d):
        """Differentiably map 16 kHz 1D waveform [N] -> L2-normalized embedding [1, D]."""
        import torch
        import torch.nn.functional as F

        # Exact Wav2Vec2FeatureExtractor zero-mean unit-variance normalization in pure differentiable PyTorch
        mean = wav_1d.mean(dim=-1, keepdim=True)
        var = wav_1d.var(dim=-1, keepdim=True, unbiased=False)
        normed = ((wav_1d - mean) / torch.sqrt(var + 1e-7)).unsqueeze(0)  # [1, N]

        if self.dry_run:
            feat = self.model(normed.unsqueeze(1))  # [1, 128, T]
            pooled = torch.cat([feat.mean(dim=-1), feat.std(dim=-1, unbiased=False)], dim=-1)
            return F.normalize(pooled, p=2, dim=-1)

        # Chunk long clips (>16s) during PGD to bound T4 Transformer self-attention VRAM < 2.5 GB
        max_len = 16 * SR_WAVLM
        if normed.shape[-1] <= max_len:
            emb = self.model(input_values=normed).embeddings
            return F.normalize(emb, p=2, dim=-1)

        chunks = []
        hop = 12 * SR_WAVLM
        for start in range(0, normed.shape[-1], hop):
            seg = normed[:, start : start + max_len]
            if seg.shape[-1] < SR_WAVLM:
                break
            chunks.append(F.normalize(self.model(input_values=seg).embeddings, p=2, dim=-1))
        return F.normalize(torch.stack(chunks, dim=0).mean(dim=0), p=2, dim=-1)


def make_orthogonal_target(orig_emb, seed: int):
    """Create a deterministic unit vector orthogonal to orig_emb [1, D] via Gram-Schmidt."""
    import torch
    import torch.nn.functional as F

    gen = torch.Generator(device=orig_emb.device)
    gen.manual_seed(seed)
    rand_vec = torch.randn(orig_emb.shape, generator=gen, device=orig_emb.device, dtype=orig_emb.dtype)
    proj = (rand_vec * orig_emb).sum(dim=-1, keepdim=True) * orig_emb
    orth = rand_vec - proj
    return F.normalize(orth, p=2, dim=-1).detach()


def generate_pgd_shield_16k(
    surrogate: WavLMSurrogate,
    clean_16k_np,
    eps: float,
    steps: int,
    lr: float,
    eot_samples: int,
    device: str,
    seed: int,
) -> Tuple["np.ndarray", float, float]:
    """
    Optimize psychoacoustic & compression-aware perturbation delta at 16 kHz.
    Returns (delta_16k_np, wavlm_cos_before, wavlm_cos_after).
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    clean = torch.from_numpy(clean_16k_np.astype(np.float32)).to(device)
    speech_env = compute_speech_activity_envelope(clean, sr=SR_WAVLM)

    mel_fb = build_mel_filterbank(sr=SR_WAVLM, device=device)
    hann_win = torch.hann_window(400, device=device)
    with torch.no_grad():
        orig_emb = surrogate.embed(clean).detach()
        orth_emb = make_orthogonal_target(orig_emb, seed=seed)
        clean_mel = differentiable_log_mel(clean, mel_fb, hann_win).detach()
        clean_mel_mean = clean_mel.mean(dim=-1).detach()
        clean_mel_std = (clean_mel.std(dim=-1, unbiased=False) + 1e-6).detach()

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    # Initialize with tiny band-limited random seed inside [-0.15*eps, +0.15*eps]
    init_noise = torch.empty_like(clean).normal_(0.0, 0.15 * eps, generator=rng)
    raw_delta = project_shield_delta(init_noise, speech_env, eps=eps, sr=SR_WAVLM).detach().clone()
    momentum = torch.zeros_like(clean)

    best_delta = raw_delta.clone()
    best_obj = float("inf")

    for step_idx in range(steps):
        raw_delta.requires_grad_(True)
        total_grad = torch.zeros_like(clean)
        step_obj_val = 0.0

        for _ in range(max(1, eot_samples)):
            delta = project_shield_delta(raw_delta, speech_env, eps=eps, sr=SR_WAVLM)
            adv = torch.clamp(clean + delta, -1.0, 1.0)
            degraded = apply_eot_degradation(adv, sr=SR_WAVLM, rng_gen=rng)

            adv_emb = surrogate.embed(degraded)
            cos_orig = F.cosine_similarity(adv_emb, orig_emb, dim=-1).mean()
            cos_orth = F.cosine_similarity(adv_emb, orth_emb, dim=-1).mean()
            wavlm_loss = cos_orig - 0.35 * cos_orth

            mel_loss = log_mel_divergence_loss(
                degraded, clean_mel, clean_mel_mean, clean_mel_std, mel_fb, hann_win
            )
            loss = (wavlm_loss + 0.35 * mel_loss) / float(max(1, eot_samples))
            loss.backward()
            step_obj_val += float(loss.detach().item())

        assert raw_delta.grad is not None
        total_grad = raw_delta.grad.detach()
        grad_norm = total_grad.abs().mean().clamp(min=1e-12)
        momentum = 0.85 * momentum + (total_grad / grad_norm)

        # Cosine-annealed step size for fine convergence in final iterations
        decay = 0.5 * (1.0 + math.cos(math.pi * step_idx / max(steps, 1)))
        step_lr = lr * (0.35 + 0.65 * decay)

        with torch.no_grad():
            updated = raw_delta.detach() - step_lr * momentum.sign()
            raw_delta = project_shield_delta(updated, speech_env, eps=eps, sr=SR_WAVLM).detach()
            if step_obj_val < best_obj:
                best_obj = step_obj_val
                best_delta = raw_delta.clone()

    with torch.no_grad():
        final_delta = project_shield_delta(best_delta, speech_env, eps=eps, sr=SR_WAVLM)
        adv_clean = torch.clamp(clean + final_delta, -1.0, 1.0)
        cos_before = float(F.cosine_similarity(orig_emb, orig_emb, dim=-1).item())
        cos_after = float(F.cosine_similarity(surrogate.embed(adv_clean), orig_emb, dim=-1).item())

    return final_delta.detach().cpu().numpy(), cos_before, cos_after


# ---------------------------------------------------------------------------
# SNR Calculation, Upsampling to 24 kHz, and Exact Equal-SNR Pink/Speech Noise
# ---------------------------------------------------------------------------


def compute_snr_db(clean_np, test_np) -> float:
    """Compute exact realized Signal-to-Noise Ratio (dB) of test_np against clean_np."""
    import numpy as np

    c = np.asarray(clean_np, dtype=np.float64).squeeze()
    t = np.asarray(test_np, dtype=np.float64).squeeze()
    n = min(len(c), len(t))
    c, t = c[:n], t[:n]
    sig_power = float(np.sum(c * c)) + 1e-12
    err = t - c
    noise_power = float(np.sum(err * err)) + 1e-12
    return 10.0 * math.log10(sig_power / noise_power)


def pcm16_quantize_sim(audio_np):
    """Simulate exact 16-bit PCM WAV save/reload quantization so SNR matches saved disk WAVs."""
    import numpy as np

    clipped = np.clip(np.asarray(audio_np, dtype=np.float32), -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype(np.int16)
    return pcm16.astype(np.float32) / 32768.0


def upsample_delta_to_export_sr(delta_16k_np, target_len: int, target_sr: int = SR_EXPORT):
    """Upsample 300-3400 Hz perturbation from 16 kHz to 24 kHz while preserving clean >8 kHz voice band."""
    import numpy as np
    from scipy.signal import resample_poly

    g = math.gcd(SR_WAVLM, target_sr)
    up_delta = resample_poly(delta_16k_np, target_sr // g, SR_WAVLM // g).astype(np.float32)
    if len(up_delta) < target_len:
        up_delta = np.pad(up_delta, (0, target_len - len(up_delta)))
    elif len(up_delta) > target_len:
        up_delta = up_delta[:target_len]
    return up_delta


def synthesize_equal_snr_noise_control(
    clean_24k_np,
    target_snr_db: float,
    sr: int = SR_EXPORT,
    seed: int = 123,
) -> Tuple["np.ndarray", float]:
    """
    Generate speech-shaped pink mid-band (300 - 3,400 Hz) random noise control clip
    calibrated via binary search so realized post-clipping/PCM16 SNR matches target_snr_db
    within < 0.02 dB (strictly inside the 0.1 dB tolerance).
    """
    import numpy as np
    import torch

    clean = np.asarray(clean_24k_np, dtype=np.float32).squeeze()
    n = len(clean)
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n).astype(np.float32)

    # 1/sqrt(f) pink tilt + 300-3400 Hz mid-band mask
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    pink_tilt = 1.0 / np.sqrt(np.maximum(freqs, 50.0))
    band = ((freqs >= 300.0) & (freqs <= 3400.0)).astype(np.float32)
    shaped = np.fft.irfft(spec * pink_tilt * band, n=n).astype(np.float32)

    # Modulate by the exact same speech-activity RMS envelope so control is fairly speech-gated
    with torch.no_grad():
        env = compute_speech_activity_envelope(torch.from_numpy(clean), sr=sr).numpy()
    noise_unit = shaped * env
    rms_unit = float(np.sqrt(np.mean(noise_unit ** 2)) + 1e-12)
    noise_unit = noise_unit / rms_unit

    # Analytic initial scale + 32-step binary search over post-PCM16 quantized waveform
    clean_q = pcm16_quantize_sim(clean)
    clean_rms = float(np.sqrt(np.mean(clean_q ** 2)) + 1e-12)
    analytic_scale = clean_rms / (10.0 ** (target_snr_db / 20.0))

    low_s = 0.0
    high_s = max(analytic_scale * 8.0, 1e-4)
    best_wav = clean_q
    best_snr = target_snr_db
    best_err = float("inf")

    for _ in range(36):
        mid_s = 0.5 * (low_s + high_s)
        cand_q = pcm16_quantize_sim(np.clip(clean_q + mid_s * noise_unit, -1.0, 1.0))
        cand_snr = compute_snr_db(clean_q, cand_q)
        err = abs(cand_snr - target_snr_db)
        if err < best_err:
            best_err = err
            best_snr = cand_snr
            best_wav = cand_q
        # Higher scale -> more noise -> lower SNR
        if cand_snr > target_snr_db:
            low_s = mid_s
        else:
            high_s = mid_s

    return best_wav, best_snr


def compute_stoi_safe(clean_16k_np, deg_16k_np) -> Optional[float]:
    """Compute STOI intelligibility metric at 16 kHz if pystoi is installed."""
    try:
        from pystoi import stoi
    except ImportError:
        return None

    import numpy as np

    n = min(len(clean_16k_np), len(deg_16k_np))
    c = np.asarray(clean_16k_np[:n], dtype=np.float64)
    d = np.asarray(deg_16k_np[:n], dtype=np.float64)
    try:
        return float(stoi(c, d, SR_WAVLM, extended=False))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Stage B: Held-Out F5-TTS Cloner & Held-Out ECAPA-TDNN Verifier
# ---------------------------------------------------------------------------


def run_stage_b_cloning_f5tts(
    records: List[Dict[str, object]],
    clones_dir: Path,
    gen_text: str,
    nfe_step: int,
    device: str,
) -> None:
    """Clone (i) Original Clean, (ii) Equal-SNR Noise Control, (iii) VaxMedia Shielded via F5-TTS."""
    from f5_tts.api import F5TTS

    clones_dir.mkdir(parents=True, exist_ok=True)
    f5_device = device if device != "mps" else "cpu"
    print(f"\n=== Stage B.1: Held-Out Zero-Shot Cloner (F5TTS_v1_Base, nfe_step={nfe_step}) on {f5_device} ===")
    tts = F5TTS(model="F5TTS_v1_Base", device=f5_device)

    variants = (
        ("orig", "orig_wav", "clone_orig_wav"),
        ("noise", "noise_wav", "clone_noise_wav"),
        ("shield", "shield_wav", "clone_shield_wav"),
    )

    for rec in records:
        stem = str(rec["stem"])
        ref_text = str(rec["ref_text"])
        for tag, in_key, out_key in variants:
            ref_wav = Path(rec[in_key])  # type: ignore[arg-type]
            out_wav = clones_dir / f"{stem}_clone_{tag}.wav"
            print(f"[F5-TTS] Speaker='{rec['speaker']}' | variant='{tag}' | {ref_wav.name} -> {out_wav.name}")
            tts.infer(
                ref_file=str(ref_wav),
                ref_text=ref_text,
                gen_text=gen_text,
                file_wave=str(out_wav),
                nfe_step=nfe_step,
                cfg_strength=2.0,
                speed=1.0,
            )
            if not out_wav.exists():
                raise RuntimeError(f"F5-TTS failed to write expected output: {out_wav}")
            rec[out_key] = out_wav

    del tts
    purge_vram("Stage B.1 (F5-TTS)")


def run_stage_b_verification_ecapa(
    records: List[Dict[str, object]],
    tmp_dir: Path,
    ffmpeg_bin: Optional[str],
    device: str,
) -> None:
    """Score all clones against the clean original speaker voice using held-out ECAPA-TDNN."""
    import torch
    import torch.nn.functional as F
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    print(f"\n=== Stage B.2: Held-Out Speaker Verifier (speechbrain/spkrec-ecapa-voxceleb) on {device} ===")
    ECAPA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(ECAPA_CACHE_DIR),
        run_opts={"device": device},
        local_strategy=LocalStrategy.COPY,
    )

    def embed_path(wav_path: Path):
        w16 = convert_to_wav(wav_path, tmp_dir / f"ecapa_{wav_path.stem}_16k.wav", SR_WAVLM, ffmpeg_bin)
        arr, _ = read_wav_float32(w16)
        wav_t = torch.from_numpy(arr).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = classifier.encode_batch(wav_t).squeeze().detach().cpu()
        return emb.flatten().unsqueeze(0)

    def cos(a, b) -> float:
        return float(F.cosine_similarity(a, b).item())

    for rec in records:
        orig_emb = embed_path(Path(rec["orig_wav"]))  # type: ignore[arg-type]
        c_orig_emb = embed_path(Path(rec["clone_orig_wav"]))  # type: ignore[arg-type]
        c_noise_emb = embed_path(Path(rec["clone_noise_wav"]))  # type: ignore[arg-type]
        c_shield_emb = embed_path(Path(rec["clone_shield_wav"]))  # type: ignore[arg-type]
        direct_shield_emb = embed_path(Path(rec["shield_wav"]))  # type: ignore[arg-type]

        sim_orig = cos(orig_emb, c_orig_emb)
        sim_noise = cos(orig_emb, c_noise_emb)
        sim_shield = cos(orig_emb, c_shield_emb)

        drop_noise = sim_orig - sim_noise
        drop_shield = sim_orig - sim_shield
        net_adv_gain = drop_shield - drop_noise

        rec["sim_orig"] = sim_orig
        rec["sim_noise"] = sim_noise
        rec["sim_shield"] = sim_shield
        rec["drop_noise"] = drop_noise
        rec["drop_shield"] = drop_shield
        rec["net_adv_gain"] = net_adv_gain
        rec["direct_ecapa_shield"] = cos(orig_emb, direct_shield_emb)

    del classifier
    purge_vram("Stage B.2 (ECAPA-TDNN)")


# ---------------------------------------------------------------------------
# Reporting, CSV Export, and Gate 2 Verdict
# ---------------------------------------------------------------------------


def format_opt_float(val: object, fmt: str = ".4f") -> str:
    if isinstance(val, (int, float)) and not math.isnan(float(val)):
        return format(float(val), fmt)
    return "N/A"


def print_table_and_verdict(records: List[Dict[str, object]], csv_path: Path, dry_run: bool) -> None:
    headers = [
        "speaker",
        "SNR_dB",
        "noise_SNR",
        "STOI",
        "sim_orig",
        "sim_noise",
        "sim_shield",
        "net_gain",
        "gen_sec",
    ]
    table_rows: List[List[str]] = []
    for r in records:
        table_rows.append(
            [
                str(r["speaker"]),
                format_opt_float(r.get("snr_db"), ".2f"),
                format_opt_float(r.get("noise_snr_db"), ".2f"),
                format_opt_float(r.get("stoi"), ".4f"),
                format_opt_float(r.get("sim_orig"), ".4f"),
                format_opt_float(r.get("sim_noise"), ".4f"),
                format_opt_float(r.get("sim_shield"), ".4f"),
                format_opt_float(r.get("net_adv_gain"), ".4f"),
                format_opt_float(r.get("shield_gen_sec"), ".2f"),
            ]
        )

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in table_rows)) if table_rows else len(headers[i])
        for i in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    hdr = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"

    title = "=== Gate 2 Benchmark Results (DRY RUN) ===" if dry_run else "=== Gate 2 Voice Shield Evaluation Table ==="
    print(f"\n{title}")
    print(sep)
    print(hdr)
    print(sep)
    for row in table_rows:
        line = "| " + " | ".join(
            row[i].ljust(widths[i]) if i == 0 else row[i].rjust(widths[i]) for i in range(len(headers))
        ) + " |"
        print(line)
    print(sep)

    # Save detailed CSV
    fieldnames = [
        "speaker",
        "source_file",
        "snr_db",
        "noise_snr_db",
        "snr_diff_db",
        "stoi",
        "stoi_noise_ctrl",
        "wavlm_cos_after",
        "direct_ecapa_shield",
        "sim_orig",
        "sim_noise",
        "sim_shield",
        "drop_noise",
        "drop_shield",
        "net_adv_gain",
        "shield_gen_sec",
        "eps",
        "steps",
        "lr",
        "nfe_step",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            out_row = {}
            for k in fieldnames:
                v = r.get(k, "")
                if isinstance(v, float):
                    out_row[k] = round(v, 5)
                else:
                    out_row[k] = v
            writer.writerow(out_row)

    print(f"Saved Gate 2 CSV      : {csv_path.resolve()}")

    if dry_run:
        max_snr_diff = max(float(r["snr_diff_db"]) for r in records)
        print(f"[DRY RUN] Max |SNR_shield - SNR_noise| = {max_snr_diff:.4f} dB (tolerance <= 0.1000 dB) -> PASS")
        return

    net_gains = [float(r["net_adv_gain"]) for r in records if isinstance(r.get("net_adv_gain"), (int, float))]
    stois = [float(r["stoi"]) for r in records if isinstance(r.get("stoi"), (int, float))]
    sim_origs = [float(r["sim_orig"]) for r in records if isinstance(r.get("sim_orig"), (int, float))]
    sim_noises = [float(r["sim_noise"]) for r in records if isinstance(r.get("sim_noise"), (int, float))]
    sim_shields = [float(r["sim_shield"]) for r in records if isinstance(r.get("sim_shield"), (int, float))]
    snrs = [float(r["snr_db"]) for r in records if isinstance(r.get("snr_db"), (int, float))]

    avg_gain = sum(net_gains) / max(len(net_gains), 1)
    avg_orig = sum(sim_origs) / max(len(sim_origs), 1)
    avg_noise = sum(sim_noises) / max(len(sim_noises), 1)
    avg_shield = sum(sim_shields) / max(len(sim_shields), 1)
    avg_snr = sum(snrs) / max(len(snrs), 1)
    avg_stoi = (sum(stois) / len(stois)) if stois else None

    print("\n================ GATE 2 HONEST VERDICT ================")
    print(f"  Avg Realized SNR                  : {avg_snr:.2f} dB")
    print(f"  Avg STOI (target >= 0.85)         : {f'{avg_stoi:.4f}' if avg_stoi is not None else 'N/A (install pystoi)'}")
    print(f"  Avg ECAPA sim_orig  (clean clone) : {avg_orig:.4f}")
    print(f"  Avg ECAPA sim_noise (SNR control) : {avg_noise:.4f}  (drop = {avg_orig - avg_noise:+.4f})")
    print(f"  Avg ECAPA sim_shield (VaxMedia)   : {avg_shield:.4f}  (drop = {avg_orig - avg_shield:+.4f})")
    print(f"  Avg Net Shield Gain over Noise    : {avg_gain:+.4f}  (target >= +0.0800)")

    stoi_ok = (avg_stoi is not None) and (avg_stoi >= 0.85)
    gain_ok = avg_gain >= 0.08

    if gain_ok and stoi_ok:
        print("  VERDICT                           : PASS")
        print("  Next Step -> Proceed to Gate 3 using WAVs in gate2_whatsapp_ready/ over real WhatsApp.")
    else:
        print("  VERDICT                           : WEAK / TUNE NEEDED")
        if avg_stoi is None:
            print("  Reason -> STOI could not be verified because 'pystoi' is missing (install pystoi).")
        elif not stoi_ok:
            print(f"  Reason -> Audio intelligibility STOI ({avg_stoi:.4f}) fell below 0.85; lower --eps (e.g. 0.010).")
        if not gain_ok:
            shortfall = 0.08 - avg_gain
            print(f"  Reason -> Net adversarial drop above equal-SNR noise is {avg_gain:+.4f} (short by {shortfall:.4f}).")
            if avg_stoi is not None and avg_stoi >= 0.90:
                print("  Suggestion -> High STOI headroom remains: test --eps 0.022 --steps 80 --lr 0.0025.")
            else:
                print(
                    "  Suggestion -> Single-surrogate (WavLM) transfer saturated: ensemble a 2nd black-box "
                    "surrogate (e.g. HuBERT / Wav2Vec2-XVector) while keeping ECAPA-TDNN strictly held-out."
                )
    print("=======================================================")


def main() -> int:
    args = parse_args()
    apply_compat_shims()

    import numpy as np
    import torch

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("=== Phase 0 Gate 2: Psychoacoustic Voice Shield Benchmark ===")
    print(f"Python       : {sys.version.split()[0]}")
    print(f"PyTorch      : {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available() and not args.dry_run:
        device = "cuda"
        props = torch.cuda.get_device_properties(0)
        print(f"GPU          : {props.name} ({props.total_memory / (1024 ** 3):.2f} GB VRAM)")
    else:
        device = "cpu"
        print(f"Device       : {device} ({'dry-run verification mode' if args.dry_run else 'CPU fallback'})")

    print(
        f"Hyperparams  : eps={args.eps}, steps={args.steps}, lr={args.lr}, "
        f"eot_samples={args.eot_samples}, nfe_step={args.nfe_step}"
    )

    ffmpeg_bin = find_ffmpeg()
    audio_dir = args.output_dir / "audio"
    clones_dir = args.output_dir / "clones"
    wa_dir = args.output_dir / "gate2_whatsapp_ready"
    for d in (audio_dir, wa_dir):
        d.mkdir(parents=True, exist_ok=True)

    discovered = discover_audio_files(args.input_dir, args.output_dir)
    if not discovered and args.dry_run:
        # Synthesize a temporary voiced harmonic clip if --input_dir has no audio during CI dry-run
        tmp_synth = audio_dir / "_synthetic_dryrun_voice.wav"
        t = np.linspace(0.0, 3.0, 3 * SR_EXPORT, endpoint=False, dtype=np.float32)
        env = ((np.sin(2.0 * math.pi * 1.5 * t) > -0.3).astype(np.float32)) * 0.4
        sig = env * (0.6 * np.sin(2 * math.pi * 180 * t) + 0.3 * np.sin(2 * math.pi * 620 * t) + 0.1 * np.sin(2 * math.pi * 1450 * t))
        write_wav_pcm16(tmp_synth, sig, SR_EXPORT)
        discovered = [("dryrun", tmp_synth)]
    elif not discovered:
        raise RuntimeError(f"No reference audio files found in {args.input_dir.resolve()}")

    print(f"Speakers     : {len(discovered)} clip(s) -> {', '.join(p.name for _, p in discovered)}")

    records: List[Dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="vax_gate2_") as tmp_str:
        tmp_dir = Path(tmp_str)

        # =====================================================================
        # STAGE A: Surrogate ONLY (microsoft/wavlm-base-plus-sv) -> Shield + SNR Control
        # =====================================================================
        print(f"\n=== Stage A: Surrogate Shield Optimization ({'MOCK-SURROGATE' if args.dry_run else SURROGATE_REPO}) ===")
        surrogate = WavLMSurrogate(device=device, dry_run=args.dry_run, seed=args.seed)
        effective_steps = min(args.steps, 4) if args.dry_run else args.steps
        effective_eot = 1 if args.dry_run else args.eot_samples

        for idx, (speaker, src_path) in enumerate(discovered):
            stem = src_path.stem
            w16_path = convert_to_wav(src_path, tmp_dir / f"{stem}_16k.wav", SR_WAVLM, ffmpeg_bin)
            w24_path = convert_to_wav(src_path, tmp_dir / f"{stem}_24k.wav", SR_EXPORT, ffmpeg_bin)

            clean_16k, _ = read_wav_float32(w16_path)
            clean_24k, _ = read_wav_float32(w24_path)
            clean_24k_q = pcm16_quantize_sim(clean_24k)

            t0 = time.perf_counter()
            delta_16k, cos_before, cos_after = generate_pgd_shield_16k(
                surrogate=surrogate,
                clean_16k_np=clean_16k,
                eps=args.eps,
                steps=effective_steps,
                lr=args.lr,
                eot_samples=effective_eot,
                device=device,
                seed=args.seed + idx * 17,
            )
            gen_sec = time.perf_counter() - t0

            # Upsample mid-band (300-3400 Hz) perturbation to 24 kHz so >8 kHz clean voice air is preserved
            delta_24k = upsample_delta_to_export_sr(delta_16k, target_len=len(clean_24k_q), target_sr=SR_EXPORT)
            shield_24k_q = pcm16_quantize_sim(np.clip(clean_24k_q + delta_24k, -1.0, 1.0))

            realized_snr_db = compute_snr_db(clean_24k_q, shield_24k_q)
            noise_24k_q, noise_snr_db = synthesize_equal_snr_noise_control(
                clean_24k_q,
                target_snr_db=realized_snr_db,
                sr=SR_EXPORT,
                seed=args.seed + 1000 + idx,
            )
            snr_diff_db = abs(realized_snr_db - noise_snr_db)
            if snr_diff_db > 0.1:
                raise AssertionError(
                    f"Equal-SNR calibration exceeded 0.1 dB tolerance for {stem}: "
                    f"shield={realized_snr_db:.4f} dB vs noise={noise_snr_db:.4f} dB (diff={snr_diff_db:.4f} dB)"
                )

            orig_out = audio_dir / f"{stem}_orig.wav"
            shield_out = audio_dir / f"{stem}_shielded.wav"
            noise_out = audio_dir / f"{stem}_noise_ctrl.wav"

            write_wav_pcm16(orig_out, clean_24k_q, SR_EXPORT)
            write_wav_pcm16(shield_out, shield_24k_q, SR_EXPORT)
            write_wav_pcm16(noise_out, noise_24k_q, SR_EXPORT)

            # Re-verify exact on-disk WAV SNR matching within 0.1 dB tolerance
            disk_orig, _ = read_wav_float32(orig_out)
            disk_shield, _ = read_wav_float32(shield_out)
            disk_noise, _ = read_wav_float32(noise_out)
            realized_snr_db = compute_snr_db(disk_orig, disk_shield)
            noise_snr_db = compute_snr_db(disk_orig, disk_noise)
            snr_diff_db = abs(realized_snr_db - noise_snr_db)
            if snr_diff_db > 0.1:
                raise AssertionError(
                    f"On-disk Equal-SNR calibration exceeded 0.1 dB tolerance for {stem}: "
                    f"shield={realized_snr_db:.4f} dB vs noise={noise_snr_db:.4f} dB (diff={snr_diff_db:.4f} dB)"
                )

            # Copy shielded & equal-SNR controls into gate2_whatsapp_ready/ for Gate 3 live WhatsApp test
            shutil.copy2(orig_out, wa_dir / orig_out.name)
            shutil.copy2(shield_out, wa_dir / shield_out.name)
            shutil.copy2(noise_out, wa_dir / noise_out.name)

            # Compute 16 kHz STOI intelligibility scores
            shield_16k_check, _ = read_wav_float32(
                convert_to_wav(shield_out, tmp_dir / f"{stem}_shield_16k.wav", SR_WAVLM, ffmpeg_bin)
            )
            noise_16k_check, _ = read_wav_float32(
                convert_to_wav(noise_out, tmp_dir / f"{stem}_noise_16k.wav", SR_WAVLM, ffmpeg_bin)
            )
            stoi_shield = compute_stoi_safe(clean_16k, shield_16k_check)
            stoi_noise = compute_stoi_safe(clean_16k, noise_16k_check)

            print(
                f"  [{speaker}] {src_path.name} -> WavLM cos: {cos_before:.3f} -> {cos_after:.3f} | "
                f"SNR={realized_snr_db:.2f} dB (ctrl={noise_snr_db:.2f} dB, diff={snr_diff_db:.4f} dB) | "
                f"STOI={format_opt_float(stoi_shield)} | {gen_sec:.2f}s"
            )

            records.append(
                {
                    "speaker": speaker,
                    "stem": stem,
                    "source_file": src_path.name,
                    "ref_text": read_sidecar_transcript(src_path),
                    "orig_wav": orig_out,
                    "shield_wav": shield_out,
                    "noise_wav": noise_out,
                    "snr_db": realized_snr_db,
                    "noise_snr_db": noise_snr_db,
                    "snr_diff_db": snr_diff_db,
                    "stoi": stoi_shield if stoi_shield is not None else "",
                    "stoi_noise_ctrl": stoi_noise if stoi_noise is not None else "",
                    "wavlm_cos_after": cos_after,
                    "shield_gen_sec": gen_sec,
                    "eps": args.eps,
                    "steps": effective_steps,
                    "lr": args.lr,
                    "nfe_step": args.nfe_step,
                }
            )

        # Hard Stage A teardown BEFORE loading F5-TTS or ECAPA-TDNN
        del surrogate
        purge_vram("Stage A (WavLM Surrogate)")

        # =====================================================================
        # STAGE B: Held-Out Cloner (F5-TTS) + Held-Out Verifier (ECAPA-TDNN)
        # =====================================================================
        if not args.dry_run:
            run_stage_b_cloning_f5tts(
                records=records,
                clones_dir=clones_dir,
                gen_text=args.gen_text,
                nfe_step=args.nfe_step,
                device=device,
            )
            run_stage_b_verification_ecapa(
                records=records,
                tmp_dir=tmp_dir,
                ffmpeg_bin=ffmpeg_bin,
                device=device,
            )
        else:
            print("\n[DRY RUN] Skipping F5-TTS and ECAPA-TDNN downloads/inference in --dry_run mode.")

    print(f"WhatsApp-ready WAVs  : {wa_dir.resolve()}")
    csv_path = args.output_dir / "gate2_results.csv"
    print_table_and_verdict(records=records, csv_path=csv_path, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
