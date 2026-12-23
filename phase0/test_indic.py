#!/usr/bin/env python3
"""
Phase 0: AI4Bharat IndicF5 zero-shot Hindi voice cloning + SpeechBrain ECAPA-TDNN
cosine similarity benchmark.

Fixes common Google Colab issues:
  1. Forces MPLBACKEND="Agg" at the very top before any imports so running from
     an isolated venv (/content/vax_env) inside Colab never fails with
     ModuleNotFoundError: No module named 'matplotlib_inline'.
  2. Loads ai4bharat/IndicF5 with low_cpu_mem_usage=False, device_map=None and
     explicit .to("cuda") to prevent 'Tensor on device cpu is not on the expected
     device meta!'.
  3. Authenticates via the HF_TOKEN environment variable for gated model access.
"""

from __future__ import annotations

import os

# Must be set unconditionally BEFORE importing matplotlib / f5_tts / torch / transformers
# because Colab injects MPLBACKEND=module://matplotlib_inline.backend_inline into child processes.
os.environ["MPLBACKEND"] = "Agg"

import argparse
import csv
import inspect
import itertools
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

AUDIO_EXTENSIONS = {".ogg", ".wav"}
SAMPLE_RATE_INDICF5 = 24000
SAMPLE_RATE_ECAPA = 16000
ECAPA_CACHE_DIR = Path("pretrained_models") / "spkrec-ecapa-voxceleb"

# Synthetic Hindi scam-style benchmark sentence for Phase 0 voice-spoofing / detection evaluation
DEFAULT_HINDI_SCAM_TEXT = (
    "नमस्ते, मैं बैंक के सुरक्षा विभाग से बोल रहा हूँ। "
    "आपके खाते में एक संदिग्ध लेनदेन दिखा है, कृपया तुरंत अपनी पहचान की पुष्टि करें।"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 0: Test ai4bharat/IndicF5 cloning and ECAPA-TDNN speaker similarity."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("data"),
        help="Folder containing reference .ogg / .wav audio files (and optional matching .txt transcripts).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs"),
        help="Folder to save cloned .wav files and indic_results.csv.",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=DEFAULT_HINDI_SCAM_TEXT,
        help="Devanagari Hindi sentence to synthesize for each reference voice.",
    )
    parser.add_argument(
        "--csv_name",
        type=str,
        default="indic_results.csv",
        help="Output CSV filename inside --output_dir (default: indic_results.csv).",
    )
    return parser.parse_args()


def apply_compat_shims() -> None:
    """Guard against minor API removals across torchaudio / torchcodec / huggingface_hub versions."""
    try:
        import numpy as np
        import soundfile as sf
        import torch
        import torchaudio

        if not hasattr(torchaudio, "list_audio_backends"):
            torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]

        orig_ta_load = torchaudio.load

        def _safe_torchaudio_load(uri, *args, **kwargs):
            try:
                return orig_ta_load(uri, *args, **kwargs)
            except RuntimeError as exc:
                if "torchcodec" not in str(exc).lower() and "backend" not in str(exc).lower():
                    raise
                data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
                tensor = torch.from_numpy(np.ascontiguousarray(data.T))
                return tensor, sr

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


def resolve_hf_token() -> str:
    """Read Hugging Face token from HF_TOKEN environment variable."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        token = os.environ.get("HUGGING_FACE_HUB_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "HF_TOKEN environment variable is not set. "
            "Accept the license at https://huggingface.co/ai4bharat/IndicF5 and export HF_TOKEN='hf_...'."
        )
    # Ensure both env vars are populated for any internal hf_hub_download calls in remote code
    os.environ["HF_TOKEN"] = token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = token
    return token


def find_ffmpeg() -> Optional[str]:
    """Find ffmpeg binary on PATH or via imageio-ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def convert_to_wav(src: Path, dst: Path, sample_rate: int, ffmpeg_bin: Optional[str]) -> Path:
    """Convert .ogg / .wav into clean mono 16-bit PCM WAV at target sample rate."""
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

    import math
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, sr = sf.read(str(src), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != sample_rate:
        g = math.gcd(sr, sample_rate)
        audio = resample_poly(audio, sample_rate // g, sr // g).astype(np.float32)
    sf.write(str(dst), audio, sample_rate, subtype="PCM_16")
    return dst


def load_wav_tensor(wav_path: Path):
    """Load mono PCM WAV into float32 tensor [1, N] without torchaudio backend dependencies."""
    import numpy as np
    import torch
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
    return torch.from_numpy(arr).unsqueeze(0), sr


def discover_inputs(input_dir: Path, output_dir: Path) -> List[Tuple[str, Path]]:
    """Discover all .ogg / .wav reference clips in input_dir."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir.resolve()}")

    out_resolved = output_dir.resolve()
    items: List[Tuple[str, Path]] = []
    for path in sorted(input_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        if path.stem.endswith("_indic_cloned"):
            continue
        if path.parent.resolve() == out_resolved and "cloned" in path.stem.lower():
            continue
        speaker = path.stem.split("_")[0].lower()
        items.append((speaker, path))
    return items


def read_ref_text(audio_path: Path) -> str:
    """Read optional sidecar transcript (<stem>.txt); empty string triggers Whisper ASR in F5-TTS."""
    txt_path = audio_path.with_suffix(".txt")
    if txt_path.exists():
        return txt_path.read_text(encoding="utf-8").strip()
    return ""


def load_indicf5(hf_token: str, device: str):
    """Load ai4bharat/IndicF5 without meta-device context and move explicitly to CUDA."""
    from transformers import AutoModel

    print(f"[IndicF5] Loading ai4bharat/IndicF5 (low_cpu_mem_usage=False, device_map=None) ...")
    model = AutoModel.from_pretrained(
        "ai4bharat/IndicF5",
        trust_remote_code=True,
        low_cpu_mem_usage=False,
        device_map=None,
        token=hf_token,
    )

    if device == "cuda":
        model = model.to("cuda")
        # Also move any non-registered helper submodules (e.g. vocoder / ema_model) if present
        for attr_name in ("vocoder", "ema_model", "mel_spec"):
            sub = getattr(model, attr_name, None)
            if sub is not None and hasattr(sub, "to"):
                setattr(model, attr_name, sub.to("cuda"))
    else:
        model = model.to(device)

    model.eval()
    print(f"[IndicF5] Model ready on device: {device}")
    return model


def load_ecapa(device: str):
    """Load SpeechBrain ECAPA-TDNN speaker embedding model."""
    apply_compat_shims()
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    ECAPA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[ECAPA] Loading speechbrain/spkrec-ecapa-voxceleb on {device} ...")
    return EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(ECAPA_CACHE_DIR),
        run_opts={"device": device},
        local_strategy=LocalStrategy.COPY,
    )


def extract_embedding(classifier, wav_path: Path, device: str):
    """Compute 1D speaker embedding tensor from a 16 kHz mono WAV."""
    import torch

    wav_tensor, _ = load_wav_tensor(wav_path)
    with torch.no_grad():
        emb = classifier.encode_batch(wav_tensor.to(device))
    return emb.squeeze().detach().cpu()


def cosine_sim(emb_a, emb_b) -> float:
    """Compute cosine similarity between two speaker embeddings."""
    import torch.nn.functional as F

    return float(F.cosine_similarity(emb_a.flatten().unsqueeze(0), emb_b.flatten().unsqueeze(0)).item())


def print_results_table(rows: List[Dict[str, object]]) -> None:
    """Print a formatted cosine similarity table to stdout."""
    headers = ["type", "speaker_a", "file_a", "speaker_b", "file_b", "cosine_sim"]
    col_keys = ["comparison_type", "speaker_a", "file_a", "speaker_b", "file_b", "cosine_similarity"]

    formatted_rows: List[List[str]] = []
    for r in rows:
        sim_val = r["cosine_similarity"]
        sim_str = f"{sim_val:.4f}" if isinstance(sim_val, (int, float)) else str(sim_val)
        formatted_rows.append(
            [
                str(r["comparison_type"]),
                str(r["speaker_a"]),
                str(r["file_a"]),
                str(r["speaker_b"]),
                str(r["file_b"]),
                sim_str,
            ]
        )

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in formatted_rows)) if formatted_rows else len(headers[i])
        for i in range(len(headers))
    ]

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"

    print("\n=== ECAPA-TDNN Cosine Similarity Table ===")
    print(sep)
    print(header_line)
    print(sep)
    for row in formatted_rows:
        line = "| " + " | ".join(
            row[i].rjust(widths[i]) if i == len(headers) - 1 else row[i].ljust(widths[i])
            for i in range(len(headers))
        ) + " |"
        print(line)
    print(sep)
    _ = col_keys


def main() -> int:
    args = parse_args()
    apply_compat_shims()

    import numpy as np
    import soundfile as sf
    import torch

    print("=== Phase 0: IndicF5 + ECAPA-TDNN Benchmark ===")
    print(f"Python      : {sys.version.split()[0]}")
    print(f"PyTorch     : {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
    if torch.cuda.is_available():
        device = "cuda"
        print(f"GPU         : {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        print("WARNING     : CUDA GPU not detected; falling back to CPU (inference will be slow).")

    hf_token = resolve_hf_token()
    inputs = discover_inputs(args.input_dir, args.output_dir)
    if not inputs:
        raise RuntimeError(f"No .ogg or .wav files found in {args.input_dir.resolve()}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = find_ffmpeg()
    print(f"Input files : {len(inputs)} ({', '.join(p.name for _, p in inputs)})")
    print(f"Output dir  : {args.output_dir.resolve()}")

    indic_model = load_indicf5(hf_token=hf_token, device=device)

    results_rows: List[Dict[str, object]] = []
    cloned_records: List[Tuple[str, Path, Path]] = []

    with tempfile.TemporaryDirectory(prefix="phase0_indic_") as tmp:
        tmp_dir = Path(tmp)
        ref_24k_map: Dict[Path, Path] = {}
        ref_16k_map: Dict[Path, Path] = {}

        for speaker, src in inputs:
            ref_24k = convert_to_wav(src, tmp_dir / f"{src.stem}_24k.wav", SAMPLE_RATE_INDICF5, ffmpeg_bin)
            ref_16k = convert_to_wav(src, tmp_dir / f"{src.stem}_16k.wav", SAMPLE_RATE_ECAPA, ffmpeg_bin)
            ref_24k_map[src] = ref_24k
            ref_16k_map[src] = ref_16k

            ref_text = read_ref_text(src)
            out_wav = args.output_dir / f"{src.stem}_indic_cloned.wav"
            print(f"\n[Clone] Speaker='{speaker}' | Ref='{src.name}' -> '{out_wav.name}'")
            if ref_text:
                print(f"        Transcript loaded from {src.with_suffix('.txt').name}")
            else:
                print("        No .txt sidecar found; allowing auto-transcription of reference prompt.")

            audio = indic_model(
                args.text,
                ref_audio_path=str(ref_24k),
                ref_text=ref_text,
            )
            arr = np.asarray(audio)
            if arr.dtype == np.int16:
                arr = arr.astype(np.float32) / 32768.0
            else:
                arr = arr.astype(np.float32)
            arr = np.squeeze(arr)
            sf.write(str(out_wav), arr, samplerate=SAMPLE_RATE_INDICF5)
            print(f"        Saved {out_wav} ({len(arr) / SAMPLE_RATE_INDICF5:.2f}s @ {SAMPLE_RATE_INDICF5} Hz)")
            cloned_records.append((speaker, src, out_wav))

        # Free IndicF5 VRAM before loading ECAPA-TDNN if memory is tight
        del indic_model
        if device == "cuda":
            torch.cuda.empty_cache()

        ecapa = load_ecapa(device=device)
        real_embs: Dict[Path, object] = {}
        by_speaker: Dict[str, List[Path]] = {}

        for speaker, src in inputs:
            real_embs[src] = extract_embedding(ecapa, ref_16k_map[src], device)
            by_speaker.setdefault(speaker, []).append(src)

        # 1. Cloned vs Real similarity
        for speaker, src, cloned_wav in cloned_records:
            cloned_16k = convert_to_wav(
                cloned_wav, tmp_dir / f"{cloned_wav.stem}_16k.wav", SAMPLE_RATE_ECAPA, ffmpeg_bin
            )
            cloned_emb = extract_embedding(ecapa, cloned_16k, device)
            sim = cosine_sim(real_embs[src], cloned_emb)
            results_rows.append(
                {
                    "comparison_type": "cloned_vs_real",
                    "speaker_a": speaker,
                    "file_a": src.name,
                    "speaker_b": speaker,
                    "file_b": cloned_wav.name,
                    "cosine_similarity": round(sim, 4),
                    "device": device,
                    "notes": "IndicF5 Hindi clone vs original reference audio",
                }
            )

        # 2. Same-speaker baseline (clip pairs or split-half)
        for speaker, paths in sorted(by_speaker.items()):
            if len(paths) >= 2:
                for a, b in itertools.combinations(paths, 2):
                    sim = cosine_sim(real_embs[a], real_embs[b])
                    results_rows.append(
                        {
                            "comparison_type": "same_speaker_pair",
                            "speaker_a": speaker,
                            "file_a": a.name,
                            "speaker_b": speaker,
                            "file_b": b.name,
                            "cosine_similarity": round(sim, 4),
                            "device": device,
                            "notes": "Two real clips from same speaker",
                        }
                    )
            else:
                src = paths[0]
                wav_t, sr = load_wav_tensor(ref_16k_map[src])
                if wav_t.shape[-1] >= sr:
                    mid = wav_t.shape[-1] // 2
                    with torch.no_grad():
                        e1 = ecapa.encode_batch(wav_t[:, :mid].to(device)).squeeze().detach().cpu()
                        e2 = ecapa.encode_batch(wav_t[:, mid:].to(device)).squeeze().detach().cpu()
                    sim = cosine_sim(e1, e2)
                    results_rows.append(
                        {
                            "comparison_type": "same_speaker_split",
                            "speaker_a": speaker,
                            "file_a": f"{src.name}[half1]",
                            "speaker_b": speaker,
                            "file_b": f"{src.name}[half2]",
                            "cosine_similarity": round(sim, 4),
                            "device": device,
                            "notes": "Non-overlapping split-half real baseline",
                        }
                    )

        # 3. Different-speaker comparisons
        for (spk_a, path_a), (spk_b, path_b) in itertools.combinations(inputs, 2):
            if spk_a == spk_b:
                continue
            sim = cosine_sim(real_embs[path_a], real_embs[path_b])
            results_rows.append(
                {
                    "comparison_type": "different_speaker",
                    "speaker_a": spk_a,
                    "file_a": path_a.name,
                    "speaker_b": spk_b,
                    "file_b": path_b.name,
                    "cosine_similarity": round(sim, 4),
                    "device": device,
                    "notes": "Cross-speaker real baseline",
                }
            )

    print_results_table(results_rows)

    csv_path = args.output_dir / args.csv_name
    fieldnames = [
        "comparison_type",
        "speaker_a",
        "file_a",
        "speaker_b",
        "file_b",
        "cosine_similarity",
        "device",
        "notes",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results_rows)

    print(f"\nSaved CSV   : {csv_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
