#!/usr/bin/env python3
"""
Phase 0 Shared Evaluation Utilities (Gate 3 WhatsApp/Opus & Gate 4 Purifier Benchmarks).

Provides:
  - Mandatory MPLBACKEND='Agg' guard and torchaudio/huggingface_hub compatibility shims
  - Cross-correlation sample lag alignment: align_signals_xcorr()
  - Aligned SNR / STOI / loudness delta evaluation: compute_audio_quality()
  - Audio codec & bitrate inspection via ffprobe / ffmpeg: probe_audio_metadata()
  - Safe percentage ratios with small-denominator protection: safe_pct_metric()
  - Tesla T4 sequential VRAM teardown: free_vram()
  - Reproducibility audit logging: write_run_manifest()
  - Working held-out F5-TTS (F5TTS_v1_Base) and ECAPA-TDNN (LocalStrategy.COPY) loaders
"""

from __future__ import annotations

import os

# Must be set unconditionally BEFORE importing matplotlib / f5_tts / torch / transformers / noisereduce
os.environ["MPLBACKEND"] = "Agg"

import datetime
import gc
import importlib.metadata
import inspect
import json
import math
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

AUDIO_EXTENSIONS = {".ogg", ".wav", ".opus", ".flac", ".mp3", ".m4a"}
SR_ECAPA = 16000
SR_F5 = 24000
ECAPA_CACHE_DIR = Path("pretrained_models") / "spkrec-ecapa-voxceleb"

DEFAULT_BENCHMARK_TEXT = (
    "Hello! This is a voice cloning and speaker verification test. "
    "Please listen carefully and check how natural the accent and tone sound."
)


def apply_compat_shims() -> None:
    """Guard against minor API removals across torchaudio, torchcodec, and huggingface_hub."""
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


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def free_vram(*objs: Any, stage_label: str = "stage") -> None:
    """Release object references, run Python GC, and clear PyTorch CUDA cache."""
    _ = objs
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
            alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2)
            reserv_mb = torch.cuda.memory_reserved() / (1024 ** 2)
            print(f"[VRAM] Freed after {stage_label} -> allocated={alloc_mb:.1f} MB | reserved={reserv_mb:.1f} MB")
            return
    except Exception:
        pass
    print(f"[MEM]  Freed after {stage_label} -> garbage collected (CPU mode)")


def find_ffmpeg() -> Optional[str]:
    """Locate ffmpeg executable from system PATH or imageio-ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def find_ffprobe() -> Optional[str]:
    """Locate ffprobe executable from system PATH or sibling directory of ffmpeg."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        return ffprobe
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        ff_path = Path(ffmpeg)
        suffix = ".exe" if sys.platform.startswith("win") else ""
        candidate = ff_path.with_name(f"ffprobe{suffix}")
        if candidate.exists():
            return str(candidate)
    return None


def write_wav_pcm16(path: Path, audio_1d, sample_rate: int) -> None:
    """Write 1D float32 array in [-1, 1] as deterministic 16-bit PCM WAV."""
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


def convert_to_wav(src: Path, dst: Path, sample_rate: int, ffmpeg_bin: Optional[str] = None) -> Path:
    """Convert any audio format (.ogg/.opus/.m4a/.wav/...) to mono PCM16 WAV at sample_rate."""
    if not src.exists():
        raise FileNotFoundError(f"Audio source file does not exist: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    ff = ffmpeg_bin or find_ffmpeg()
    if ff:
        subprocess.check_call(
            [
                ff,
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

    from scipy.signal import resample_poly

    try:
        import soundfile as sf

        audio, sr = sf.read(str(src), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
    except ImportError:
        if src.suffix.lower() != ".wav":
            raise RuntimeError(
                f"Cannot decode non-WAV file '{src.name}' without ffmpeg or soundfile installed."
            )
        audio, sr = read_wav_float32(src)

    if sr != sample_rate:
        g = math.gcd(sr, sample_rate)
        audio = resample_poly(audio, sample_rate // g, sr // g).astype("float32")
    write_wav_pcm16(dst, audio, sample_rate)
    return dst


def read_sidecar_transcript(audio_path: Path) -> str:
    """Load optional sidecar transcript <stem>.txt if present."""
    txt_path = audio_path.with_suffix(".txt")
    if txt_path.exists():
        return txt_path.read_text(encoding="utf-8").strip()
    return ""


# ---------------------------------------------------------------------------
# 1. Cross-Correlation Alignment & 2. Aligned Audio Quality Metrics
# ---------------------------------------------------------------------------


def align_signals_xcorr(
    ref,
    deg,
    sr: int,
    max_shift_ms: float = 80.0,
) -> Tuple["np.ndarray", "np.ndarray", float]:
    """
    Align degraded waveform `deg` to reference `ref` via bounded FFT cross-correlation.

    Opus/WhatsApp codecs and spectral denoisers frequently introduce 15-50 ms of lookahead
    delay and minor trailing padding. Finds best integer lag within +/- max_shift_ms, trims
    both signals to their aligned overlap, and returns (ref_aligned, deg_aligned, lag_ms).
    Positive lag_ms means `deg` was delayed relative to `ref`.
    """
    import numpy as np
    from scipy.signal import correlate, correlation_lags

    r = np.asarray(ref, dtype=np.float64).squeeze()
    d = np.asarray(deg, dtype=np.float64).squeeze()
    if r.ndim != 1 or d.ndim != 1 or len(r) == 0 or len(d) == 0:
        raise ValueError("align_signals_xcorr requires non-empty 1D waveforms.")

    max_lag = max(1, int(round((max_shift_ms / 1000.0) * float(sr))))
    r_zm = r - np.mean(r)
    d_zm = d - np.mean(d)

    # correlate(d, r): peak at positive lag L when d[t + L] aligns with r[t] (d is delayed by L)
    xcorr = correlate(d_zm, r_zm, mode="full", method="fft")
    lags = correlation_lags(len(d_zm), len(r_zm), mode="full")

    valid_mask = (lags >= -max_lag) & (lags <= max_lag)
    if np.any(valid_mask):
        valid_lags = lags[valid_mask]
        valid_corr = np.abs(xcorr[valid_mask])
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


def compute_audio_quality(
    ref,
    deg,
    sr: int,
    max_shift_ms: float = 80.0,
) -> Dict[str, Optional[float]]:
    """
    Compute aligned SNR_dB, STOI (graceful None fallback if pystoi missing),
    lag_ms, and loudness delta rms_db_diff (20*log10(RMS_deg / RMS_ref)).
    """
    import numpy as np
    from scipy.signal import resample_poly

    r_al, d_al, lag_ms = align_signals_xcorr(ref, deg, sr=sr, max_shift_ms=max_shift_ms)
    r64 = r_al.astype(np.float64)
    d64 = d_al.astype(np.float64)

    sig_pow = float(np.sum(r64 * r64)) + 1e-12
    err_pow = float(np.sum((d64 - r64) ** 2)) + 1e-12
    snr_db = 10.0 * math.log10(sig_pow / err_pow)

    rms_ref = math.sqrt(sig_pow / max(len(r64), 1))
    rms_deg = math.sqrt((float(np.sum(d64 * d64)) + 1e-12) / max(len(d64), 1))
    rms_db_diff = 20.0 * math.log10((rms_deg + 1e-12) / (rms_ref + 1e-12))

    stoi_val: Optional[float] = None
    try:
        from pystoi import stoi

        if sr != SR_ECAPA:
            g = math.gcd(sr, SR_ECAPA)
            r_16k = resample_poly(r64, SR_ECAPA // g, sr // g)
            d_16k = resample_poly(d64, SR_ECAPA // g, sr // g)
        else:
            r_16k, d_16k = r64, d64
        n16 = min(len(r_16k), len(d_16k))
        if n16 >= SR_ECAPA // 4:
            stoi_val = float(stoi(r_16k[:n16], d_16k[:n16], SR_ECAPA, extended=False))
    except ImportError:
        stoi_val = None
    except Exception:
        stoi_val = None

    return {
        "snr_db": snr_db,
        "stoi": stoi_val,
        "lag_ms": lag_ms,
        "rms_db_diff": rms_db_diff,
    }


# ---------------------------------------------------------------------------
# 3. Codec / Bitrate Metadata Probing
# ---------------------------------------------------------------------------


def probe_audio_metadata(path: Path) -> Dict[str, Any]:
    """
    Extract codec, sample_rate, channels, bitrate_kbps, and duration_sec via ffprobe,
    falling back to `ffmpeg -i` stderr parsing (e.g. imageio-ffmpeg) or WAV header inspection.
    """
    if not path.exists():
        raise FileNotFoundError(f"Cannot probe missing audio file: {path}")

    size_bytes = path.stat().st_size
    info: Dict[str, Any] = {
        "file": path.name,
        "codec": "unknown",
        "sample_rate": None,
        "channels": None,
        "bitrate_kbps": None,
        "duration_sec": None,
        "size_bytes": size_bytes,
        "probe_tool": "fallback",
    }

    ffprobe_bin = find_ffprobe()
    if ffprobe_bin:
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "quiet",
                    "-print_format",
                    "json",
                    "-show_format",
                    "-show_streams",
                    str(path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout or "{}")
            fmt = payload.get("format", {}) or {}
            streams = payload.get("streams", []) or []
            aud = next((s for s in streams if s.get("codec_type") == "audio"), streams[0] if streams else {})

            dur = fmt.get("duration") or aud.get("duration")
            br = aud.get("bit_rate") or fmt.get("bit_rate")
            info["codec"] = str(aud.get("codec_name") or "unknown")
            info["sample_rate"] = int(aud["sample_rate"]) if aud.get("sample_rate") else None
            info["channels"] = int(aud["channels"]) if aud.get("channels") else None
            info["duration_sec"] = round(float(dur), 3) if dur is not None else None
            if br is not None:
                info["bitrate_kbps"] = round(float(br) / 1000.0, 2)
            elif info["duration_sec"] and info["duration_sec"] > 0:
                info["bitrate_kbps"] = round((size_bytes * 8.0) / (info["duration_sec"] * 1000.0), 2)
            info["probe_tool"] = "ffprobe"
            return info
        except Exception:
            pass

    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin:
        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-hide_banner", "-i", str(path)],
                capture_output=True,
                text=True,
            )
            stderr = proc.stderr or ""
            dur_m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
            if dur_m:
                h, m, s = int(dur_m.group(1)), int(dur_m.group(2)), float(dur_m.group(3))
                info["duration_sec"] = round(h * 3600 + m * 60 + s, 3)

            br_m = re.search(r"bitrate:\s*(\d+(?:\.\d+)?)\s*kb/s", stderr)
            if br_m:
                info["bitrate_kbps"] = round(float(br_m.group(1)), 2)

            st_m = re.search(r"Stream\s+#\d+:\d+.*?Audio:\s*([a-zA-Z0-9_]+)(.*)", stderr)
            if st_m:
                info["codec"] = st_m.group(1).lower()
                rest = st_m.group(2)
                sr_m = re.search(r"(\d+)\s*Hz", rest)
                if sr_m:
                    info["sample_rate"] = int(sr_m.group(1))
                if "mono" in rest.lower():
                    info["channels"] = 1
                elif "stereo" in rest.lower():
                    info["channels"] = 2
                else:
                    ch_m = re.search(r"(\d+)\s*channels?", rest.lower())
                    if ch_m:
                        info["channels"] = int(ch_m.group(1))

            if info["bitrate_kbps"] is None and info["duration_sec"] and info["duration_sec"] > 0:
                info["bitrate_kbps"] = round((size_bytes * 8.0) / (info["duration_sec"] * 1000.0), 2)
            info["probe_tool"] = "ffmpeg_stderr"
            return info
        except Exception:
            pass

    # Pure-Python fallback via soundfile or scipy WAV reader
    try:
        import soundfile as sf

        sf_info = sf.info(str(path))
        info["codec"] = str(sf_info.subtype or sf_info.format).lower()
        info["sample_rate"] = int(sf_info.samplerate)
        info["channels"] = int(sf_info.channels)
        info["duration_sec"] = round(float(sf_info.duration), 3)
        if info["duration_sec"] > 0:
            info["bitrate_kbps"] = round((size_bytes * 8.0) / (info["duration_sec"] * 1000.0), 2)
        info["probe_tool"] = "soundfile"
        return info
    except Exception:
        pass

    if path.suffix.lower() == ".wav":
        arr, sr = read_wav_float32(path)
        dur_s = len(arr) / float(sr) if sr > 0 else 0.0
        info["codec"] = "pcm_wav"
        info["sample_rate"] = sr
        info["channels"] = 1
        info["duration_sec"] = round(dur_s, 3)
        if dur_s > 0:
            info["bitrate_kbps"] = round((size_bytes * 8.0) / (dur_s * 1000.0), 2)
        info["probe_tool"] = "scipy_wav"

    return info


# ---------------------------------------------------------------------------
# 4. Safe Percentage Helper & 6. Run Manifest Writer
# ---------------------------------------------------------------------------


def safe_pct_metric(
    numerator: Optional[float],
    denominator: Optional[float],
    min_abs_denom: float = 0.05,
) -> Tuple[Optional[float], str]:
    """
    Safely compute (numerator / denominator) * 100.0.
    If denominator is None, NaN, or < min_abs_denom (including <= 0 where baseline shield
    produced insufficient or negative drop), return (None, 'N/A (baseline drop too small)').
    """
    if numerator is None or denominator is None:
        return None, "N/A (missing input metric)"
    if math.isnan(float(numerator)) or math.isnan(float(denominator)):
        return None, "N/A (NaN metric)"
    if float(denominator) < float(min_abs_denom):
        return None, "N/A (baseline drop too small)"
    pct = (float(numerator) / float(denominator)) * 100.0
    return pct, "OK"


def _pkg_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"
    except Exception:
        return "unknown"


def write_run_manifest(
    output_dir: Path,
    script_name: str,
    args_dict: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write run_manifest.json capturing git state, CLI flags, GPU hardware, ffmpeg, and package versions."""
    output_dir.mkdir(parents=True, exist_ok=True)

    git_commit = "unknown"
    git_dirty = False
    try:
        git_commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        )
        status_out = (
            subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True).strip()
        )
        git_dirty = bool(status_out)
    except Exception:
        pass

    ffmpeg_bin = find_ffmpeg()
    ffmpeg_version = "not_found"
    if ffmpeg_bin:
        try:
            ver_proc = subprocess.run([ffmpeg_bin, "-version"], capture_output=True, text=True)
            first_line = (ver_proc.stdout or "").splitlines()
            if first_line:
                ffmpeg_version = first_line[0].strip()
        except Exception:
            pass

    gpu_info: Dict[str, Any] = {"cuda_available": False, "device_count": 0, "devices": []}
    try:
        import torch

        gpu_info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            cnt = torch.cuda.device_count()
            gpu_info["device_count"] = cnt
            for idx in range(cnt):
                props = torch.cuda.get_device_properties(idx)
                gpu_info["devices"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_vram_gb": round(props.total_memory / (1024 ** 3), 3),
                    }
                )
    except Exception:
        pass

    clean_args: Dict[str, Any] = {}
    for k, v in args_dict.items():
        if isinstance(v, Path):
            clean_args[k] = str(v)
        elif isinstance(v, (list, tuple)):
            clean_args[k] = [str(x) if isinstance(x, Path) else x for x in v]
        else:
            clean_args[k] = v

    tracked_pkgs = (
        "torch",
        "torchaudio",
        "numpy",
        "f5-tts",
        "transformers",
        "speechbrain",
        "noisereduce",
        "pystoi",
        "scipy",
        "soundfile",
    )
    manifest: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "script_name": script_name,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cli_args": clean_args,
        "gpu": gpu_info,
        "ffmpeg": {
            "binary": ffmpeg_bin or "not_found",
            "ffprobe_binary": find_ffprobe() or "not_found",
            "version": ffmpeg_version,
        },
        "package_versions": {pkg: _pkg_version(pkg) for pkg in tracked_pkgs},
    }
    if extra:
        manifest["extra"] = extra

    out_path = output_dir / "run_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# 7. Held-Out Model Loaders (Matching phase0/gate2_shield_benchmark.py)
# ---------------------------------------------------------------------------


def load_f5tts_cloner(device: str):
    """Load held-out F5-TTS (F5TTS_v1_Base) cloner matching Gate 2."""
    apply_compat_shims()
    from f5_tts.api import F5TTS

    f5_device = device if device != "mps" else "cpu"
    print(f"[F5-TTS] Loading held-out F5TTS_v1_Base on {f5_device} ...")
    return F5TTS(model="F5TTS_v1_Base", device=f5_device)


def clone_with_f5tts(
    tts,
    ref_wav: Path,
    out_wav: Path,
    gen_text: str = DEFAULT_BENCHMARK_TEXT,
    ref_text: str = "",
    nfe_step: int = 32,
) -> Path:
    """Synthesize zero-shot clone via F5-TTS and fail loudly if output WAV is missing."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tts.infer(
        ref_file=str(ref_wav),
        ref_text=ref_text,
        gen_text=gen_text,
        file_wave=str(out_wav),
        nfe_step=nfe_step,
        cfg_strength=2.0,
        speed=1.0,
    )
    if not out_wav.exists() or out_wav.stat().st_size == 0:
        raise RuntimeError(f"F5-TTS failed to synthesize output WAV: {out_wav}")
    return out_wav


def load_ecapa_verifier(device: str, cache_dir: Path = ECAPA_CACHE_DIR):
    """Load held-out SpeechBrain ECAPA-TDNN verifier using LocalStrategy.COPY."""
    apply_compat_shims()
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[ECAPA] Loading held-out speechbrain/spkrec-ecapa-voxceleb on {device} ...")
    return EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(cache_dir),
        run_opts={"device": device},
        local_strategy=LocalStrategy.COPY,
    )


def extract_ecapa_embedding(
    classifier,
    audio_path: Path,
    tmp_dir: Path,
    ffmpeg_bin: Optional[str],
    device: str,
):
    """Convert audio_path to 16 kHz mono WAV and extract [1, D] ECAPA speaker embedding."""
    import torch

    tag = f"ecapa_{abs(hash(str(audio_path.resolve())))}_{audio_path.stem}_16k.wav"
    w16 = convert_to_wav(audio_path, tmp_dir / tag, SR_ECAPA, ffmpeg_bin)
    arr, _ = read_wav_float32(w16)
    wav_t = torch.from_numpy(arr).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = classifier.encode_batch(wav_t).squeeze().detach().cpu()
    return emb.flatten().unsqueeze(0)


def ecapa_cosine(emb_a, emb_b) -> float:
    """Compute cosine similarity between two [1, D] ECAPA embeddings."""
    import torch.nn.functional as F

    return float(F.cosine_similarity(emb_a, emb_b).item())


def format_metric(val: Any, fmt: str = ".4f") -> str:
    """Format optional numeric value cleanly for ASCII tables."""
    if isinstance(val, (int, float)) and not math.isnan(float(val)):
        return format(float(val), fmt)
    return "N/A"


def print_ascii_table(title: str, headers: List[str], rows: List[List[str]], left_align_cols: int = 2) -> None:
    """Render a clean bordered ASCII table to stdout."""
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows)) if rows else len(headers[i])
        for i in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    hdr = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"
    print(f"\n{title}")
    print(sep)
    print(hdr)
    print(sep)
    for r in rows:
        line = "| " + " | ".join(
            r[i].ljust(widths[i]) if i < left_align_cols else r[i].rjust(widths[i])
            for i in range(len(headers))
        ) + " |"
        print(line)
    print(sep)
