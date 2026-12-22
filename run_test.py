#!/usr/bin/env python3
"""
vaxmedia-lab: Speaker verification (SpeechBrain ECAPA-TDNN) and
Indian-accent-friendly zero-shot voice cloning benchmark.

Steps:
  1. Check GPU availability (CUDA / MPS / CPU).
  2. Install (if missing) and use SpeechBrain ECAPA-TDNN to compare
     same-speaker vs different-speaker (including jyot vs raj) cosine similarity
     across audio files in ./data/.
  3. Run an Indian-accent-friendly zero-shot voice cloner:
       IndicF5 -> F5-TTS -> XTTS-v2 fallback (proper Devanagari Hindi).
  4. Re-score cloned audio against real reference clips and save all cloned
     .wav files and results.csv into ./outputs/.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import itertools
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
MODEL_CACHE_DIR = Path("pretrained_models") / "spkrec-ecapa-voxceleb"
AUDIO_EXTENSIONS = {".wav", ".ogg", ".opus", ".mp3", ".flac", ".m4a"}
SAMPLE_RATE_ECAPA = 16000
SAMPLE_RATE_TTS = 24000

DEFAULT_HINDI_TEXT = (
    "नमस्ते! यह आवाज़ क्लोनिंग और स्पीकर वेरिफिकेशन का परीक्षण है। "
    "कृपया इसे ध्यान से सुनें और इसकी स्पष्टता जांचें।"
)
DEFAULT_ENGLISH_TEXT = (
    "Hello! This is a voice cloning and speaker verification test. "
    "Please listen carefully and check how natural the accent and tone sound."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ECAPA-TDNN speaker verification and zero-shot voice cloning."
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR, help="Input directory with audio clips."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR, help="Directory for cloned WAVs and results.csv."
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "indicf5", "f5tts", "xtts"),
        default="auto",
        help="Voice cloning backend preference (default: auto).",
    )
    parser.add_argument(
        "--hindi-text",
        type=str,
        default=DEFAULT_HINDI_TEXT,
        help="Devanagari Hindi text for IndicF5 / XTTS-v2 synthesis.",
    )
    parser.add_argument(
        "--english-text",
        type=str,
        default=DEFAULT_ENGLISH_TEXT,
        help="English text for F5-TTS synthesis.",
    )
    parser.add_argument(
        "--skip-cloning",
        action="store_true",
        help="Run only GPU check and ECAPA-TDNN similarity analysis.",
    )
    parser.add_argument(
        "--no-install",
        action="store_true",
        help="Do not automatically pip install missing core packages.",
    )
    parser.add_argument(
        "--install-tts-fallback",
        action="store_true",
        help="Allow auto-installing f5-tts or coqui-tts if no TTS backend is installed.",
    )
    parser.add_argument(
        "--accept-coqui-tos",
        action="store_true",
        help="Set COQUI_TOS_AGREED=1 when falling back to Coqui XTTS-v2.",
    )
    parser.add_argument(
        "--speakers",
        nargs="*",
        default=None,
        help="Optional subset of speakers to clone (default: all discovered speakers).",
    )
    return parser.parse_args()


def ensure_package(import_name: str, pip_name: Optional[str] = None, auto_install: bool = True) -> bool:
    """Return True if import_name can be imported, installing via pip if requested."""
    try:
        importlib.import_module(import_name)
        return True
    except ImportError:
        if not auto_install:
            return False
        pkg = pip_name or import_name
        print(f"[setup] Installing missing package: {pkg} ...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])
            importlib.invalidate_caches()
            importlib.import_module(import_name)
            return True
        except Exception as exc:
            print(f"[setup] Failed to install {pkg}: {exc}")
            return False


def check_gpu() -> str:
    """Check GPU availability and return the selected PyTorch device string."""
    import torch

    print("\n=== Step 1: GPU Availability Check ===")
    print(f"Python       : {sys.version.split()[0]}")
    print(f"PyTorch      : {torch.__version__}")
    print(f"CUDA built   : {torch.version.cuda}")

    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        print(f"CUDA status  : AVAILABLE ({count} device(s))")
        for idx in range(count):
            props = torch.cuda.get_device_properties(idx)
            vram_gb = props.total_memory / (1024 ** 3)
            print(f"  GPU [{idx}]    : {props.name} ({vram_gb:.2f} GB VRAM)")
        return "cuda"

    mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if mps_available:
        print("CUDA status  : Not available (using Apple Silicon MPS)")
        return "mps"

    print("CUDA status  : NOT AVAILABLE -> falling back to CPU")
    print("  Tip: Install a CUDA-enabled PyTorch build or run on a GPU runtime (e.g. Colab T4) for fast TTS cloning.")
    return "cpu"


def find_ffmpeg() -> Optional[str]:
    """Locate ffmpeg from PATH or imageio-ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def convert_to_wav(src: Path, dst: Path, sample_rate: int, ffmpeg_bin: Optional[str]) -> Path:
    """Convert any audio file to mono 16-bit PCM WAV at the requested sample rate."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if ffmpeg_bin:
        cmd = [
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
        subprocess.check_call(cmd)
        return dst

    # Fallback via soundfile + scipy resampling if ffmpeg is unavailable
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    import math

    audio, sr = sf.read(str(src), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != sample_rate:
        g = math.gcd(sr, sample_rate)
        audio = resample_poly(audio, sample_rate // g, sr // g).astype(np.float32)
    sf.write(str(dst), audio, sample_rate, subtype="PCM_16")
    return dst


def load_wav_tensor(wav_path: Path):
    """Load a mono WAV file directly into a float32 PyTorch tensor [1, N] without torchaudio backend issues."""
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


def discover_audio_files(data_dir: Path) -> List[Tuple[str, Path]]:
    """Return sorted (speaker_name, audio_path) tuples found in data_dir."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir.resolve()}")

    items: List[Tuple[str, Path]] = []
    for path in sorted(data_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            speaker = path.stem.split("_")[0].lower()
            items.append((speaker, path))
    return items


def cosine_similarity(emb_a, emb_b) -> float:
    """Compute cosine similarity between two 1D embedding tensors."""
    import torch.nn.functional as F

    return float(F.cosine_similarity(emb_a.flatten().unsqueeze(0), emb_b.flatten().unsqueeze(0)).item())


def load_ecapa_classifier(device: str, auto_install: bool):
    """Install (if needed) and load SpeechBrain ECAPA-TDNN speaker verification model."""
    for imp, pkg in (("numpy", "numpy"), ("scipy", "scipy"), ("soundfile", "soundfile"), ("speechbrain", "speechbrain")):
        if not ensure_package(imp, pkg, auto_install=auto_install):
            raise RuntimeError(f"Required package '{pkg}' is not available. Install it with: pip install {pkg}")

    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[ecapa] Loading speechbrain/spkrec-ecapa-voxceleb on {device} ...")
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(MODEL_CACHE_DIR),
        run_opts={"device": device},
        local_strategy=LocalStrategy.COPY,  # Avoids Windows symlink privilege errors (WinError 1314)
    )
    return classifier


def encode_tensor(classifier, waveform, device: str):
    """Extract normalized 1D speaker embedding tensor from waveform [1, N]."""
    import torch

    with torch.no_grad():
        emb = classifier.encode_batch(waveform.to(device))
    return emb.squeeze().detach().cpu()


def run_ecapa_comparisons(
    classifier,
    speakers_audio: List[Tuple[str, Path]],
    wav_16k_map: Dict[Path, Path],
    device: str,
) -> Tuple[List[Dict[str, object]], Dict[Path, object]]:
    """Compare same-speaker vs different-speaker cosine similarity."""
    print("\n=== Step 2: SpeechBrain ECAPA-TDNN Speaker Similarity ===")
    embeddings: Dict[Path, object] = {}
    by_speaker: Dict[str, List[Path]] = {}
    durations: Dict[Path, float] = {}

    for speaker, src in speakers_audio:
        wav, sr = load_wav_tensor(wav_16k_map[src])
        durations[src] = wav.shape[-1] / float(sr)
        embeddings[src] = encode_tensor(classifier, wav, device)
        by_speaker.setdefault(speaker, []).append(src)
        print(f"  Embedded {src.name} (speaker={speaker}, duration={durations[src]:.2f}s)")

    rows: List[Dict[str, object]] = []
    same_scores: List[float] = []
    diff_scores: List[float] = []
    jyot_raj_score: Optional[float] = None

    print("\n--- Same-Speaker Baseline ---")
    for speaker, paths in sorted(by_speaker.items()):
        if len(paths) >= 2:
            for a, b in itertools.combinations(paths, 2):
                sim = cosine_similarity(embeddings[a], embeddings[b])
                same_scores.append(sim)
                print(f"  {speaker} ({a.name} vs {b.name}) : {sim:.4f}")
                rows.append(
                    {
                        "comparison_type": "same_speaker_clip_pair",
                        "speaker_a": speaker,
                        "file_a": a.name,
                        "speaker_b": speaker,
                        "file_b": b.name,
                        "cosine_similarity": round(sim, 4),
                        "backend": "ecapa-tdnn",
                        "device": device,
                        "notes": "Two distinct clips from the same speaker",
                    }
                )
        else:
            src = paths[0]
            wav, sr = load_wav_tensor(wav_16k_map[src])
            total_samples = wav.shape[-1]
            if total_samples >= sr:  # at least 1.0s total -> >=0.5s halves
                mid = total_samples // 2
                emb_first = encode_tensor(classifier, wav[:, :mid], device)
                emb_second = encode_tensor(classifier, wav[:, mid:], device)
                sim = cosine_similarity(emb_first, emb_second)
                same_scores.append(sim)
                print(f"  {speaker} ({src.name} half1 vs half2) : {sim:.4f}  [split-half baseline]")
                rows.append(
                    {
                        "comparison_type": "same_speaker_split_half",
                        "speaker_a": speaker,
                        "file_a": f"{src.name}[first_half]",
                        "speaker_b": speaker,
                        "file_b": f"{src.name}[second_half]",
                        "cosine_similarity": round(sim, 4),
                        "backend": "ecapa-tdnn",
                        "device": device,
                        "notes": f"Single clip ({durations[src]:.2f}s) split into two non-overlapping halves",
                    }
                )
            else:
                print(f"  {speaker} ({src.name}) too short ({durations[src]:.2f}s) for split-half baseline")

    print("\n--- Different-Speaker Comparisons ---")
    for (spk_a, path_a), (spk_b, path_b) in itertools.combinations(speakers_audio, 2):
        if spk_a == spk_b:
            continue
        sim = cosine_similarity(embeddings[path_a], embeddings[path_b])
        diff_scores.append(sim)
        pair_tag = ""
        if {spk_a, spk_b} == {"jyot", "raj"}:
            jyot_raj_score = sim
            pair_tag = "  <-- TARGET (jyot vs raj)"
        print(f"  {spk_a} ({path_a.name}) vs {spk_b} ({path_b.name}) : {sim:.4f}{pair_tag}")
        rows.append(
            {
                "comparison_type": "different_speaker",
                "speaker_a": spk_a,
                "file_a": path_a.name,
                "speaker_b": spk_b,
                "file_b": path_b.name,
                "cosine_similarity": round(sim, 4),
                "backend": "ecapa-tdnn",
                "device": device,
                "notes": "target_pair_jyot_vs_raj" if pair_tag else "cross_speaker_pair",
            }
        )

    print("\n--- Similarity Summary ---")
    if same_scores:
        print(f"  Mean same-speaker similarity      : {sum(same_scores) / len(same_scores):.4f}")
    if diff_scores:
        print(f"  Mean different-speaker similarity : {sum(diff_scores) / len(diff_scores):.4f}")
    if same_scores and diff_scores:
        gap = (sum(same_scores) / len(same_scores)) - (sum(diff_scores) / len(diff_scores))
        print(f"  Separation gap (same - diff)      : {gap:.4f}")
    if jyot_raj_score is not None:
        print(f"  jyot vs raj cosine similarity     : {jyot_raj_score:.4f}")

    return rows, embeddings


def read_sidecar_transcript(audio_path: Path) -> str:
    """Load optional transcript from data/<stem>.txt if present."""
    txt_path = audio_path.with_suffix(".txt")
    if txt_path.exists():
        return txt_path.read_text(encoding="utf-8").strip()
    return ""


def try_init_indicf5(device: str):
    """Attempt to load ai4bharat/IndicF5 (gated Hugging Face model)."""
    import transformers
    from transformers import AutoModel

    print("[tts] Trying IndicF5 (ai4bharat/IndicF5) ...")
    model = AutoModel.from_pretrained("ai4bharat/IndicF5", trust_remote_code=True)
    if device == "cuda":
        model = model.to(device)
    _ = transformers.__version__
    return model


def try_init_f5tts(device: str, install_fallback: bool):
    """Attempt to load F5-TTS (F5TTS_v1_Base)."""
    if not ensure_package("f5_tts", "f5-tts", auto_install=install_fallback):
        raise ImportError("f5-tts is not installed (install with: pip install f5-tts)")
    from f5_tts.api import F5TTS

    print(f"[tts] Trying F5-TTS (F5TTS_v1_Base) on {device} ...")
    return F5TTS(model="F5TTS_v1_Base", device=device if device != "mps" else "cpu")


def try_init_xtts(device: str, install_fallback: bool, accept_coqui_tos: bool):
    """Attempt to load Coqui XTTS-v2 (supports Devanagari Hindi via language='hi')."""
    if accept_coqui_tos:
        os.environ["COQUI_TOS_AGREED"] = "1"
    if not ensure_package("TTS", "coqui-tts", auto_install=install_fallback):
        raise ImportError("coqui-tts is not installed (install with: pip install coqui-tts)")
    from TTS.api import TTS

    target_device = device if device == "cuda" else "cpu"
    print(f"[tts] Trying XTTS-v2 (tts_models/multilingual/multi-dataset/xtts_v2) on {target_device} ...")
    return TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(target_device)


def run_voice_cloning(
    backend_pref: str,
    speakers_audio: List[Tuple[str, Path]],
    wav_tts_map: Dict[Path, Path],
    output_dir: Path,
    device: str,
    hindi_text: str,
    english_text: str,
    install_tts_fallback: bool,
    accept_coqui_tos: bool,
    speaker_filter: Optional[List[str]],
) -> Tuple[Optional[str], List[Tuple[str, Path, Path]], List[str]]:
    """Run zero-shot voice cloning using the first available backend."""
    print("\n=== Step 3: Indian-Accent-Friendly Zero-Shot Voice Cloning ===")
    order = (
        ["indicf5", "f5tts", "xtts"]
        if backend_pref == "auto"
        else [backend_pref]
    )

    chosen_backend: Optional[str] = None
    model = None
    errors: List[str] = []

    for candidate in order:
        try:
            if candidate == "indicf5":
                model = try_init_indicf5(device)
            elif candidate == "f5tts":
                model = try_init_f5tts(device, install_fallback=install_tts_fallback)
            elif candidate == "xtts":
                model = try_init_xtts(
                    device,
                    install_fallback=install_tts_fallback,
                    accept_coqui_tos=accept_coqui_tos,
                )
            chosen_backend = candidate
            print(f"[tts] Selected backend: {chosen_backend}")
            break
        except Exception as exc:
            msg = f"{candidate}: {exc}"
            errors.append(msg)
            print(f"[tts] Backend unavailable -> {msg}")

    if chosen_backend is None or model is None:
        print("\n[tts] No zero-shot TTS backend could be loaded.")
        print("      Install one of the following and re-run:")
        print("        - IndicF5 : pip install git+https://github.com/ai4bharat/IndicF5.git transformers  (+ huggingface-cli login)")
        print("        - F5-TTS  : pip install f5-tts")
        print("        - XTTS-v2 : pip install coqui-tts  (and run with --accept-coqui-tos or COQUI_TOS_AGREED=1)")
        return None, [], errors

    import numpy as np
    import soundfile as sf

    allowed = {s.lower() for s in speaker_filter} if speaker_filter else None
    generated: List[Tuple[str, Path, Path]] = []

    for speaker, src in speakers_audio:
        if allowed and speaker not in allowed:
            continue
        ref_wav = wav_tts_map[src]
        ref_text = read_sidecar_transcript(src)
        out_path = output_dir / f"{src.stem}_cloned_{chosen_backend}.wav"

        print(f"\n[tts] Cloning speaker '{speaker}' from {src.name} -> {out_path.name}")
        if not ref_text and chosen_backend in ("indicf5", "f5tts"):
            print(
                f"      Tip: No sidecar transcript found at {src.with_suffix('.txt')}. "
                "Add one for best accent & cloning accuracy."
            )

        try:
            if chosen_backend == "indicf5":
                audio = model(
                    hindi_text,
                    ref_audio_path=str(ref_wav),
                    ref_text=ref_text,
                )
                arr = np.asarray(audio)
                if arr.dtype == np.int16:
                    arr = arr.astype(np.float32) / 32768.0
                sf.write(str(out_path), arr.astype(np.float32), samplerate=SAMPLE_RATE_TTS)
            elif chosen_backend == "f5tts":
                model.infer(
                    ref_file=str(ref_wav),
                    ref_text=ref_text,
                    gen_text=english_text,
                    file_wave=str(out_path),
                    nfe_step=32,
                    cfg_strength=2.0,
                    speed=1.0,
                )
            elif chosen_backend == "xtts":
                model.tts_to_file(
                    text=hindi_text,
                    file_path=str(out_path),
                    speaker_wav=str(ref_wav),
                    language="hi",
                )

            if out_path.exists():
                print(f"      Saved: {out_path}")
                generated.append((speaker, src, out_path))
            else:
                errors.append(f"clone_{speaker}: output file was not created")
        except Exception as exc:
            msg = f"clone_{speaker} ({chosen_backend}): {exc}"
            errors.append(msg)
            print(f"      ERROR: {msg}")

    return chosen_backend, generated, errors


def save_results_csv(rows: List[Dict[str, object]], output_path: Path) -> None:
    """Write all comparison and cloning evaluation rows to CSV."""
    fieldnames = [
        "comparison_type",
        "speaker_a",
        "file_a",
        "speaker_b",
        "file_b",
        "cosine_similarity",
        "backend",
        "device",
        "notes",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Ensure core packages needed for Step 1 & Step 2
    if not ensure_package("torch", "torch", auto_install=not args.no_install):
        print("[error] PyTorch is required. Install it from https://pytorch.org/")
        return 1

    device = check_gpu()
    speakers_audio = discover_audio_files(args.data_dir)
    if not speakers_audio:
        print(f"[error] No audio files found in {args.data_dir.resolve()}")
        return 1

    print(f"\nFound {len(speakers_audio)} audio file(s) in {args.data_dir}:")
    for speaker, path in speakers_audio:
        print(f"  - {path.name} (speaker={speaker})")

    ffmpeg_bin = find_ffmpeg()
    print(f"Audio converter: {ffmpeg_bin if ffmpeg_bin else 'soundfile+scipy fallback'}")

    results_rows: List[Dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="vaxmedia_") as tmp:
        tmp_dir = Path(tmp)
        wav_16k_map: Dict[Path, Path] = {}
        wav_tts_map: Dict[Path, Path] = {}

        for _, src in speakers_audio:
            wav_16k_map[src] = convert_to_wav(src, tmp_dir / f"{src.stem}_16k.wav", SAMPLE_RATE_ECAPA, ffmpeg_bin)
            wav_tts_map[src] = convert_to_wav(src, tmp_dir / f"{src.stem}_24k.wav", SAMPLE_RATE_TTS, ffmpeg_bin)

        classifier = load_ecapa_classifier(device=device, auto_install=not args.no_install)
        ecapa_rows, ref_embeddings = run_ecapa_comparisons(classifier, speakers_audio, wav_16k_map, device)
        results_rows.extend(ecapa_rows)

        if not args.skip_cloning:
            backend_used, generated, tts_errors = run_voice_cloning(
                backend_pref=args.backend,
                speakers_audio=speakers_audio,
                wav_tts_map=wav_tts_map,
                output_dir=args.output_dir,
                device=device,
                hindi_text=args.hindi_text,
                english_text=args.english_text,
                install_tts_fallback=args.install_tts_fallback,
                accept_coqui_tos=args.accept_coqui_tos,
                speaker_filter=args.speakers,
            )

            if generated:
                print("\n--- Cloned vs Real Speaker Similarity (ECAPA-TDNN) ---")
                for speaker, ref_src, cloned_wav in generated:
                    cloned_16k = convert_to_wav(
                        cloned_wav,
                        tmp_dir / f"{cloned_wav.stem}_16k.wav",
                        SAMPLE_RATE_ECAPA,
                        ffmpeg_bin,
                    )
                    wav_t, _ = load_wav_tensor(cloned_16k)
                    cloned_emb = encode_tensor(classifier, wav_t, device)
                    sim = cosine_similarity(ref_embeddings[ref_src], cloned_emb)
                    print(f"  {speaker} (real={ref_src.name} vs cloned={cloned_wav.name}) : {sim:.4f}")
                    results_rows.append(
                        {
                            "comparison_type": "cloned_vs_real",
                            "speaker_a": speaker,
                            "file_a": ref_src.name,
                            "speaker_b": speaker,
                            "file_b": cloned_wav.name,
                            "cosine_similarity": round(sim, 4),
                            "backend": backend_used or "unknown",
                            "device": device,
                            "notes": "Zero-shot clone similarity against original speaker clip",
                        }
                    )

            for err in tts_errors:
                results_rows.append(
                    {
                        "comparison_type": "tts_status",
                        "speaker_a": "",
                        "file_a": "",
                        "speaker_b": "",
                        "file_b": "",
                        "cosine_similarity": "",
                        "backend": backend_used or args.backend,
                        "device": device,
                        "notes": err,
                    }
                )
        else:
            print("\n[tts] Skipping voice cloning (--skip-cloning specified).")

    csv_path = args.output_dir / "results.csv"
    save_results_csv(results_rows, csv_path)
    print(f"\n=== Step 4: Outputs Saved ===")
    print(f"Results CSV : {csv_path.resolve()}")
    wav_outputs = sorted(args.output_dir.glob("*.wav"))
    print(f"Cloned WAVs : {len(wav_outputs)} file(s) in {args.output_dir.resolve()}")
    for w in wav_outputs:
        print(f"  - {w.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
