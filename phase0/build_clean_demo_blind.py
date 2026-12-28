#!/usr/bin/env python3
"""
Phase 0 — Fair High-Fidelity F5-TTS Demo & Leak-Free Blind Pack Builder (`phase0/build_clean_demo_blind.py`).

Eliminates F5-TTS reference-boundary word-bleed, mid-word >12s auto-cropping, and Whisper ASR
hallucinations on `03_clone_from_original.wav` by applying official F5-TTS inference best practices
IDENTICALLY across all compared reference clips (`orig`, `shielded`, and optional `post_channel`):

  1. Identical Input Hygiene & Parity Preprocessing:
     - Converts every reference clip to 24 kHz mono 16-bit PCM WAV.
     - Trims cleanly to `<= --max_ref_sec` (default `10.0`s) BEFORE silence padding (logging a
       clear warning if trimmed) so F5-TTS never triggers silent `>12s` mid-word auto-cropping.
     - Computes aligned `STOI` and `SNR_dB` vs. raw `--orig_wav` BEFORE silence padding so
       audio quality metrics remain 100% unbiased.
     - Normalizes `--ref_text` (`strip` + trailing `". "`) and `--gen_text` (single leading space
       `" "` + zero ALL-CAPS acronyms by default).
     - Appends exact `--pad_silence_sec` (default `1.0`s) pure zeros to EVERY reference WAV
       identically and saves preprocessed references under `<output_dir>/preprocessed_refs/`.
  2. Strict Sequential Tesla T4 (15 GB VRAM) Lifecycle (`AGENTS.md`):
     - Stage A: Held-out `F5TTS_v1_Base` alone in VRAM -> clones all preprocessed refs with
       identical `ref_text`, `gen_text`, `nfe_step`, `cfg_strength`, `speed`, and deterministic
       `seed` -> `del tts; free_vram()`.
     - Stage B: Held-out `ECAPA-TDNN` alone in VRAM -> scores every clone against raw
       `--orig_wav` -> `del classifier; free_vram()`.
  3. Zero-Leak Blind Listening Pack:
     - `<output_dir>/demo_tracks/` : Labelled `01_original.wav` .. `04_clone_from_shielded.wav`
       (+ optional `05_clone_post_channel.wav`).
     - `<output_dir>/blind_pack/`  : 100% shareable folder containing ONLY `reference_original.wav`,
       shuffled `sample_A.wav`, `sample_B.wav` (, `sample_C.wav`), and `FRIEND_INSTRUCTIONS.txt`.
     - `<private_key_dir>/answer_key.json` : Stored OUTSIDE `blind_pack/` (default
       `<output_dir>_private_key/answer_key.json`) using the exact schema expected by
       `phase0/build_blind_test_pack.py --responses_csv`.
"""

from __future__ import annotations

import os

# Mandatory headless Matplotlib guard BEFORE any scientific/audio imports
os.environ["MPLBACKEND"] = "Agg"

import argparse
import inspect
import json
import math
import random
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import build_blind_test_pack as btp  # noqa: E402
import eval_utils as eu  # noqa: E402

# Clean conversational English target sentence without ALL-CAPS acronyms (leading space added by normalizer)
DEFAULT_CLEAN_DEMO_GEN_TEXT = (
    "Hello, please listen carefully to my voice on this quick call and check whether "
    "my natural tone, accent, and speaking rhythm sound familiar to you."
)
SAMPLE_LETTERS: Tuple[str, ...] = ("A", "B", "C")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a strictly fair high-fidelity F5-TTS audio demo and leak-free blind listening pack."
    )
    parser.add_argument(
        "--orig_wav",
        type=Path,
        default=None,
        help="Clean 6-9s raw speaker audio file (required unless --dry_run).",
    )
    parser.add_argument(
        "--shielded_wav",
        type=Path,
        default=None,
        help="Corresponding VaxMedia-shielded audio file (required unless --dry_run).",
    )
    parser.add_argument(
        "--post_channel_wav",
        type=Path,
        default=None,
        help="Optional post-WhatsApp / post-YouTube / post-Instagram shielded audio file.",
    )
    parser.add_argument(
        "--ref_text",
        type=str,
        default=None,
        help="Exact manual transcript spoken in --orig_wav (required unless --dry_run).",
    )
    parser.add_argument(
        "--gen_text",
        type=str,
        default=DEFAULT_CLEAN_DEMO_GEN_TEXT,
        help="Target English sentence synthesized identically for all clips (auto-prefixed with a single leading space).",
    )
    parser.add_argument(
        "--pad_silence_sec",
        type=float,
        default=1.0,
        help="Trailing pure silence (seconds) appended identically to every reference WAV before F5-TTS cloning (default: 1.0).",
    )
    parser.add_argument(
        "--max_ref_sec",
        type=float,
        default=10.0,
        help="Maximum reference duration (seconds) BEFORE padding to prevent F5-TTS >12s mid-word auto-crop (default: 10.0).",
    )
    parser.add_argument(
        "--nfe_step",
        type=int,
        default=64,
        help="Held-out F5-TTS flow-matching NFE steps applied identically to all clips (default: 64).",
    )
    parser.add_argument(
        "--cfg_strength",
        type=float,
        default=2.0,
        help="Held-out F5-TTS classifier-free guidance strength applied identically to all clips (default: 2.0).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Held-out F5-TTS synthesis speed factor applied identically to all clips (default: 1.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for F5-TTS cloning parity and blind sample_A/B/C shuffle (default: 42).",
    )
    parser.add_argument(
        "--threshold_json",
        type=Path,
        default=None,
        help="Optional Gate 1 gate1_threshold.json for calibrated ACCEPT/REJECT clone classification.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs") / "clean_demo_blind",
        help="Output directory for demo_tracks/, blind_pack/, demo_fairness_manifest.json, and demo_summary.md.",
    )
    parser.add_argument(
        "--private_key_dir",
        type=Path,
        default=None,
        help="Private directory OUTSIDE blind_pack/ for answer_key.json (default: <output_dir>_private_key).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Verify 1.0s silence padding, max_ref_sec trim guard, text normalization, external private key isolation, and zero label leaks.",
    )
    return parser.parse_args()


def normalize_ref_text(raw_ref_text: str) -> str:
    """Strip outer whitespace/punctuation and enforce exact trailing `'. '` boundary token."""
    cleaned = raw_ref_text.strip()
    if not cleaned:
        raise ValueError("--ref_text cannot be empty or whitespace-only.")
    core = cleaned.rstrip(".?!,;: ")
    if not core:
        raise ValueError("--ref_text must contain spoken words.")
    return core + ". "


def normalize_gen_text(raw_gen_text: str) -> str:
    """Ensure exactly one leading space `' '` before target sentence for F5-TTS boundary stability."""
    cleaned = raw_gen_text.strip()
    if not cleaned:
        raise ValueError("--gen_text cannot be empty or whitespace-only.")
    return " " + cleaned


def resolve_private_key_dir(output_dir: Path, private_key_dir: Optional[Path]) -> Path:
    """
    Resolve `--private_key_dir` (default `<output_dir>_private_key`) and enforce that it can
    NEVER reside inside `<output_dir>/blind_pack/`.
    """
    out_resolved = output_dir.resolve()
    blind_resolved = (out_resolved / "blind_pack").resolve()
    if private_key_dir is None:
        priv = out_resolved.parent / f"{out_resolved.name}_private_key"
    else:
        priv = private_key_dir.resolve()

    if priv == blind_resolved or blind_resolved in priv.parents:
        raise ValueError(
            f"--private_key_dir ({priv}) MUST NOT be inside shareable blind_pack/ ({blind_resolved})."
        )
    return priv


def load_optional_eer_threshold(threshold_json: Optional[Path]) -> Tuple[Optional[float], Optional[str]]:
    if threshold_json is None:
        return None, None
    if not threshold_json.is_file():
        raise FileNotFoundError(f"--threshold_json not found: {threshold_json.resolve()}")
    raw = json.loads(threshold_json.read_text(encoding="utf-8"))
    val = raw.get("eer_threshold")
    if val is None or raw.get("status") == "DRY_RUN_NO_MODEL_SCORES":
        return None, "UNSCORED_DRY_RUN_JSON"
    try:
        thr = float(val)
        return (None, None) if math.isnan(thr) else (thr, str(raw.get("calibration_mode", "CALIBRATED")))
    except (TypeError, ValueError):
        return None, None


def classify_at_threshold(sim: Optional[float], thr: Optional[float]) -> str:
    if sim is None or thr is None:
        return "N/A"
    return "ACCEPT" if sim >= thr else "REJECT"


def preprocess_reference_wav(
    src_path: Path,
    unpadded_dst: Path,
    padded_dst: Path,
    max_ref_sec: float,
    pad_silence_sec: float,
    ffmpeg_bin: Optional[str],
    label: str,
) -> Dict[str, Any]:
    """
    Convert `src_path` to 24 kHz mono PCM16, trim to `<= max_ref_sec` BEFORE padding,
    write `unpadded_dst` (for unbiased listening & STOI/SNR), append `pad_silence_sec`
    zeros, and write `padded_dst` (for F5-TTS reference input).
    """
    import numpy as np

    if not src_path.exists() or not src_path.is_file():
        raise FileNotFoundError(f"Input audio file for '{label}' not found: {src_path.resolve()}")
    if max_ref_sec <= 1.0:
        raise ValueError(f"--max_ref_sec must be > 1.0s (got {max_ref_sec}).")
    if pad_silence_sec < 0.0:
        raise ValueError(f"--pad_silence_sec must be >= 0.0s (got {pad_silence_sec}).")

    eu.convert_to_wav(src_path, unpadded_dst, sample_rate=eu.SR_F5, ffmpeg_bin=ffmpeg_bin)
    arr, sr = eu.read_wav_float32(unpadded_dst)
    assert sr == eu.SR_F5

    raw_dur_sec = float(len(arr)) / float(sr)
    max_samples = int(round(float(max_ref_sec) * float(sr)))
    was_trimmed = False
    if len(arr) > max_samples:
        was_trimmed = True
        print(
            f"[WARNING] '{label}' ({src_path.name}) duration {raw_dur_sec:.2f}s exceeds "
            f"--max_ref_sec={max_ref_sec:.2f}s -> trimming cleanly to {max_ref_sec:.2f}s BEFORE padding."
        )
        arr = arr[:max_samples]
        eu.write_wav_pcm16(unpadded_dst, arr, sr)

    trimmed_dur_sec = float(len(arr)) / float(sr)
    pad_samples = int(round(float(pad_silence_sec) * float(sr)))
    if pad_samples > 0:
        padded_arr = np.concatenate([arr, np.zeros(pad_samples, dtype=np.float32)])
    else:
        padded_arr = arr.copy()

    eu.write_wav_pcm16(padded_dst, padded_arr, sr)
    padded_dur_sec = float(len(padded_arr)) / float(sr)

    return {
        "label": label,
        "source_file": str(src_path),
        "unpadded_24k_wav": unpadded_dst,
        "padded_24k_wav": padded_dst,
        "unpadded_array": arr,
        "raw_duration_sec": round(raw_dur_sec, 4),
        "trimmed_duration_sec": round(trimmed_dur_sec, 4),
        "padded_duration_sec": round(padded_dur_sec, 4),
        "pad_samples": pad_samples,
        "was_trimmed": was_trimmed,
    }


def invoke_f5tts_fair(
    infer_fn: Callable[..., Any],
    ref_wav: Path,
    out_wav: Path,
    ref_text: str,
    gen_text: str,
    nfe_step: int,
    cfg_strength: float,
    speed: float,
    seed: int,
) -> None:
    """
    Signature-verified wrapper around `F5TTS.infer` ensuring identical seed, `ref_text`,
    `gen_text`, `nfe_step`, `cfg_strength`, and `speed` across every cloned condition
    without risking a `TypeError` across `f5-tts` minor builds.
    """
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    eu.seed_everything(seed)

    sig_params = inspect.signature(infer_fn).parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())

    required_kwargs: Dict[str, Any] = {
        "ref_file": str(ref_wav),
        "ref_text": ref_text,
        "gen_text": gen_text,
        "file_wave": str(out_wav),
        "nfe_step": int(nfe_step),
        "cfg_strength": float(cfg_strength),
        "speed": float(speed),
    }
    for k in required_kwargs:
        if (not accepts_varkw) and (k not in sig_params):
            raise TypeError(f"F5TTS.infer signature missing expected parameter '{k}': {list(sig_params.keys())}")

    if accepts_varkw or ("seed" in sig_params):
        required_kwargs["seed"] = int(seed)
    if ("remove_silence" in sig_params) and ("remove_silence" not in required_kwargs):
        required_kwargs["remove_silence"] = False

    infer_fn(**required_kwargs)


def audit_bindings_for_clean_demo() -> None:
    """Verify exact `eval_utils` and `build_blind_test_pack` function signatures before GPU run."""
    assert eu.SR_ECAPA == 16000 and eu.SR_F5 == 24000
    expected_eu = {
        "apply_compat_shims": [],
        "seed_everything": ["seed"],
        "find_ffmpeg": [],
        "convert_to_wav": ["src", "dst", "sample_rate", "ffmpeg_bin"],
        "read_wav_float32": ["wav_path"],
        "write_wav_pcm16": ["path", "audio_1d", "sample_rate"],
        "compute_audio_quality": ["ref", "deg", "sr", "max_shift_ms"],
        "load_f5tts_cloner": ["device"],
        "load_ecapa_verifier": ["device", "cache_dir"],
        "extract_ecapa_embedding": ["classifier", "audio_path", "tmp_dir", "ffmpeg_bin", "device"],
        "ecapa_cosine": ["emb_a", "emb_b"],
        "write_run_manifest": ["output_dir", "script_name", "args_dict", "extra"],
    }
    for fn_name, exp_params in expected_eu.items():
        fn = getattr(eu, fn_name, None)
        if fn is None or not callable(fn):
            raise AssertionError(f"eval_utils missing '{fn_name}'")
        got = list(inspect.signature(fn).parameters.keys())
        if got != exp_params:
            raise AssertionError(f"Signature mismatch on eval_utils.{fn_name}: expected {exp_params}, got {got}")

    assert "stage_label" in inspect.signature(eu.free_vram).parameters
    assert list(inspect.signature(btp.tally_responses).parameters.keys()) == ["output_dir", "responses_csv"]


def build_clean_demo_and_blind_pack(
    orig_wav: Path,
    shielded_wav: Path,
    post_channel_wav: Optional[Path],
    raw_ref_text: str,
    raw_gen_text: str,
    pad_silence_sec: float,
    max_ref_sec: float,
    nfe_step: int,
    cfg_strength: float,
    speed: float,
    seed: int,
    threshold_json: Optional[Path],
    output_dir: Path,
    private_key_dir: Optional[Path],
    dry_run: bool = False,
) -> Dict[str, Any]:
    eu.apply_compat_shims()
    eu.seed_everything(seed)

    import torch

    ffmpeg_bin = eu.find_ffmpeg()
    device = "cuda" if (torch.cuda.is_available() and not dry_run) else "cpu"
    eer_thr, cal_mode = load_optional_eer_threshold(threshold_json)

    norm_ref_text = normalize_ref_text(raw_ref_text)
    norm_gen_text = normalize_gen_text(raw_gen_text)
    priv_dir = resolve_private_key_dir(output_dir=output_dir, private_key_dir=private_key_dir)

    demo_tracks_dir = output_dir / "demo_tracks"
    preproc_dir = output_dir / "preprocessed_refs"
    blind_dir = output_dir / "blind_pack"
    for d in (output_dir, demo_tracks_dir, preproc_dir, blind_dir, priv_dir):
        d.mkdir(parents=True, exist_ok=True)

    speaker_id = orig_wav.stem.split("_")[0].lower() or "speaker"

    # -------------------------------------------------------------------------
    # Step 1: Identical Input Hygiene, Pre-Padding STOI/SNR, & Silence Padding
    # -------------------------------------------------------------------------
    prep_orig = preprocess_reference_wav(
        src_path=orig_wav,
        unpadded_dst=demo_tracks_dir / "01_original.wav",
        padded_dst=preproc_dir / "01_orig_ref_padded_24k.wav",
        max_ref_sec=max_ref_sec,
        pad_silence_sec=pad_silence_sec,
        ffmpeg_bin=ffmpeg_bin,
        label="orig",
    )
    prep_shield = preprocess_reference_wav(
        src_path=shielded_wav,
        unpadded_dst=demo_tracks_dir / "02_shielded.wav",
        padded_dst=preproc_dir / "02_shielded_ref_padded_24k.wav",
        max_ref_sec=max_ref_sec,
        pad_silence_sec=pad_silence_sec,
        ffmpeg_bin=ffmpeg_bin,
        label="shielded",
    )
    qual_shield = eu.compute_audio_quality(
        prep_orig["unpadded_array"],
        prep_shield["unpadded_array"],
        sr=eu.SR_F5,
    )

    prep_post: Optional[Dict[str, Any]] = None
    qual_post: Optional[Dict[str, Optional[float]]] = None
    if post_channel_wav is not None:
        prep_post = preprocess_reference_wav(
            src_path=post_channel_wav,
            unpadded_dst=preproc_dir / "03_post_channel_unpadded_24k.wav",
            padded_dst=preproc_dir / "03_post_channel_ref_padded_24k.wav",
            max_ref_sec=max_ref_sec,
            pad_silence_sec=pad_silence_sec,
            ffmpeg_bin=ffmpeg_bin,
            label="post_channel",
        )
        qual_post = eu.compute_audio_quality(
            prep_orig["unpadded_array"],
            prep_post["unpadded_array"],
            sr=eu.SR_F5,
        )

    # -------------------------------------------------------------------------
    # Step 2: Stage A (Held-Out F5TTS_v1_Base) & Stage B (Held-Out ECAPA-TDNN)
    # -------------------------------------------------------------------------
    clone_orig_wav = demo_tracks_dir / "03_clone_from_original.wav"
    clone_shield_wav = demo_tracks_dir / "04_clone_from_shielded.wav"
    clone_post_wav = demo_tracks_dir / "05_clone_post_channel.wav"

    sim_orig: Optional[float] = None
    sim_shield: Optional[float] = None
    sim_post: Optional[float] = None
    clone_wall_s = 0.0
    verify_wall_s = 0.0

    if dry_run:
        # Schema & packaging check only (zero fake ECAPA scores emitted)
        shutil.copy2(prep_orig["unpadded_24k_wav"], clone_orig_wav)
        shutil.copy2(prep_shield["unpadded_24k_wav"], clone_shield_wav)
        if prep_post is not None:
            shutil.copy2(prep_post["unpadded_24k_wav"], clone_post_wav)
    else:
        print(
            f"\n=== Stage A: Fair Held-Out F5TTS_v1_Base Cloning "
            f"(nfe_step={nfe_step}, cfg={cfg_strength}, speed={speed}, seed={seed}) ==="
        )
        t_c0 = time.perf_counter()
        tts = eu.load_f5tts_cloner(device=device)
        clone_targets: List[Tuple[str, Path, Path]] = [
            ("orig", prep_orig["padded_24k_wav"], clone_orig_wav),
            ("shielded", prep_shield["padded_24k_wav"], clone_shield_wav),
        ]
        if prep_post is not None:
            clone_targets.append(("post_channel", prep_post["padded_24k_wav"], clone_post_wav))

        for cond_name, ref_p, out_p in clone_targets:
            print(f"[F5-TTS Fair Parity] Cloning '{cond_name}' ({ref_p.name}) -> {out_p.name}")
            invoke_f5tts_fair(
                infer_fn=tts.infer,
                ref_wav=ref_p,
                out_wav=out_p,
                ref_text=norm_ref_text,
                gen_text=norm_gen_text,
                nfe_step=nfe_step,
                cfg_strength=cfg_strength,
                speed=speed,
                seed=seed,
            )
            if not out_p.is_file() or out_p.stat().st_size == 0:
                raise RuntimeError(f"F5-TTS failed to synthesize output WAV: {out_p}")

        del tts
        eu.free_vram(stage_label="Clean Demo Stage A (F5-TTS)")
        clone_wall_s = time.perf_counter() - t_c0

        print("\n=== Stage B: Held-Out ECAPA-TDNN Verification vs. Raw --orig_wav ===")
        t_v0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="vax_clean_demo_ecapa_") as tmp_str:
            tmp_dir = Path(tmp_str)
            classifier = eu.load_ecapa_verifier(device=device)
            emb_raw_orig = eu.extract_ecapa_embedding(classifier, orig_wav, tmp_dir, ffmpeg_bin, device)
            emb_c_orig = eu.extract_ecapa_embedding(classifier, clone_orig_wav, tmp_dir, ffmpeg_bin, device)
            emb_c_shield = eu.extract_ecapa_embedding(classifier, clone_shield_wav, tmp_dir, ffmpeg_bin, device)
            sim_orig = eu.ecapa_cosine(emb_raw_orig, emb_c_orig)
            sim_shield = eu.ecapa_cosine(emb_raw_orig, emb_c_shield)
            if prep_post is not None:
                emb_c_post = eu.extract_ecapa_embedding(classifier, clone_post_wav, tmp_dir, ffmpeg_bin, device)
                sim_post = eu.ecapa_cosine(emb_raw_orig, emb_c_post)
            del classifier
            eu.free_vram(stage_label="Clean Demo Stage B (ECAPA-TDNN)")
        verify_wall_s = time.perf_counter() - t_v0

    drop_shield = (sim_orig - sim_shield) if (sim_orig is not None and sim_shield is not None) else None
    drop_post = (sim_orig - sim_post) if (sim_orig is not None and sim_post is not None) else None

    # -------------------------------------------------------------------------
    # Step 3: Build Leak-Free `blind_pack/` + External `answer_key.json`
    # -------------------------------------------------------------------------
    # Clean any stale files inside blind_pack/ to guarantee zero accidental remnants
    for existing in list(blind_dir.iterdir()):
        if existing.is_file():
            existing.unlink()

    shutil.copy2(demo_tracks_dir / "01_original.wav", blind_dir / "reference_original.wav")

    candidates: List[Dict[str, Any]] = [
        {
            "filename": "03_clone_from_original.wav",
            "track": "03",
            "condition_label": "Unprotected Baseline Clone (Track 03)",
            "ecapa_sim": round(sim_orig, 5) if sim_orig is not None else None,
            "stoi": None,
            "snr_db": None,
            "src_path": clone_orig_wav,
        },
        {
            "filename": "04_clone_from_shielded.wav",
            "track": "04",
            "condition_label": "Pre-Upload Shielded Clone (Track 04)",
            "ecapa_sim": round(sim_shield, 5) if sim_shield is not None else None,
            "stoi": round(float(qual_shield["stoi"]), 4) if qual_shield["stoi"] is not None else None,
            "snr_db": round(float(qual_shield["snr_db"]), 3) if qual_shield["snr_db"] is not None else None,
            "src_path": clone_shield_wav,
        },
    ]
    if prep_post is not None and qual_post is not None:
        candidates.append(
            {
                "filename": "05_clone_post_channel.wav",
                "track": "05",
                "condition_label": "Post-Channel Shielded Clone (Track 05)",
                "ecapa_sim": round(sim_post, 5) if sim_post is not None else None,
                "stoi": round(float(qual_post["stoi"]), 4) if qual_post["stoi"] is not None else None,
                "snr_db": round(float(qual_post["snr_db"]), 3) if qual_post["snr_db"] is not None else None,
                "src_path": clone_post_wav,
            }
        )

    rng = random.Random(seed)
    shuffled = list(candidates)
    rng.shuffle(shuffled)

    samples_mapping: Dict[str, Dict[str, Any]] = {}
    sample_names: List[str] = []
    for idx, item in enumerate(shuffled):
        s_key = f"sample_{SAMPLE_LETTERS[idx]}"
        sample_names.append(s_key)
        dst_sample = blind_dir / f"{s_key}.wav"
        shutil.copy2(item["src_path"], dst_sample)
        samples_mapping[s_key] = {
            "sample_file": dst_sample.name,
            "original_filename": item["filename"],
            "original_track": item["track"],
            "condition_label": item["condition_label"],
            "ecapa_sim": item["ecapa_sim"],
            "stoi": item["stoi"],
            "snr_db": item["snr_db"],
        }

    instr_txt = btp._build_friend_instructions(sample_names)
    (blind_dir / "FRIEND_INSTRUCTIONS.txt").write_text(instr_txt, encoding="utf-8", newline="\n")

    now_utc = datetime.now(timezone.utc).isoformat()
    answer_key = {
        "generated_at_utc": now_utc,
        "warning": "PRIVATE EXPERIMENTER KEY — STORED OUTSIDE blind_pack/ SO LISTENERS CANNOT SEE LABELS.",
        "seed": seed,
        "speaker": speaker_id,
        "demo_tracks_dir": str(demo_tracks_dir),
        "blind_pack_dir": str(blind_dir),
        "reference_file": "reference_original.wav",
        "samples": samples_mapping,
    }
    key_path = priv_dir / "answer_key.json"
    key_path.write_text(json.dumps(answer_key, indent=2) + "\n", encoding="utf-8", newline="\n")

    # -------------------------------------------------------------------------
    # Step 4: Write `demo_fairness_manifest.json`, `demo_summary.md`, & `run_manifest.json`
    # -------------------------------------------------------------------------
    orig_verdict = classify_at_threshold(sim_orig, eer_thr)
    shield_verdict = classify_at_threshold(sim_shield, eer_thr)
    post_verdict = classify_at_threshold(sim_post, eer_thr) if prep_post is not None else "N/A"

    fairness_manifest: Dict[str, Any] = {
        "generated_at_utc": now_utc,
        "dry_run": dry_run,
        "speaker": speaker_id,
        "parity_parameters": {
            "identical_across_all_conditions": True,
            "ref_text_normalized": norm_ref_text,
            "gen_text_normalized": norm_gen_text,
            "max_ref_sec_before_pad": max_ref_sec,
            "pad_silence_sec": pad_silence_sec,
            "sample_rate_hz": eu.SR_F5,
            "nfe_step": nfe_step,
            "cfg_strength": cfg_strength,
            "speed": speed,
            "seed": seed,
        },
        "preprocessing": {
            "orig": {k: (str(v) if isinstance(v, Path) else v) for k, v in prep_orig.items() if k != "unpadded_array"},
            "shielded": {
                k: (str(v) if isinstance(v, Path) else v) for k, v in prep_shield.items() if k != "unpadded_array"
            },
            "post_channel": (
                {k: (str(v) if isinstance(v, Path) else v) for k, v in prep_post.items() if k != "unpadded_array"}
                if prep_post is not None
                else "N/A"
            ),
        },
        "quality_vs_orig_unpadded": {
            "shielded": qual_shield,
            "post_channel": qual_post if qual_post is not None else "N/A",
        },
        "cloning_evaluation": {
            "eer_threshold": eer_thr,
            "calibration_mode": cal_mode,
            "sim_orig": round(sim_orig, 5) if sim_orig is not None else "N/A",
            "sim_shielded": round(sim_shield, 5) if sim_shield is not None else "N/A",
            "sim_post_channel": round(sim_post, 5) if sim_post is not None else "N/A",
            "drop_shielded": round(drop_shield, 5) if drop_shield is not None else "N/A",
            "drop_post_channel": round(drop_post, 5) if drop_post is not None else "N/A",
            "orig_verdict": orig_verdict,
            "shielded_verdict": shield_verdict,
            "post_channel_verdict": post_verdict,
        },
        "paths": {
            "demo_tracks_dir": str(demo_tracks_dir),
            "blind_pack_dir": str(blind_dir),
            "private_answer_key": str(key_path),
            "tally_cli_command": f"python phase0/build_blind_test_pack.py --output_dir {priv_dir.as_posix()} --responses_csv responses.csv",
        },
        "wall_clock_sec": {
            "clone_s": round(clone_wall_s, 3),
            "verify_s": round(verify_wall_s, 3),
        },
    }
    fairness_path = output_dir / "demo_fairness_manifest.json"
    fairness_path.write_text(json.dumps(fairness_manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    thr_disp = f"{eer_thr:.4f} ({cal_mode})" if eer_thr is not None else "N/A (not provided)"
    md_lines = [
        f"# VaxMedia Fair High-Fidelity F5-TTS Demo & Blind Pack — Speaker `{speaker_id}`",
        "",
        f"- **Generated (UTC):** {now_utc}",
        f"- **Cloning Parity:** `F5TTS_v1_Base` (`nfe_step={nfe_step}`, `cfg_strength={cfg_strength}`, `speed={speed}`, `seed={seed}`, `max_ref_sec={max_ref_sec}s`, `pad_silence_sec={pad_silence_sec}s`)",
        f"- **Normalized `ref_text`:** `{norm_ref_text}`",
        f"- **Normalized `gen_text`:** `{norm_gen_text}`",
        f"- **Calibrated Gate 1 EER Threshold:** `{thr_disp}`",
        f"- **Shareable Blind Folder (Zero Leaks):** `{blind_dir}`",
        f"- **Private Answer Key (Keep Secret):** `{key_path}`",
        "",
        "## Track Metrics (Quality Computed Pre-Padding; ECAPA Scored vs. Raw `--orig_wav`)",
        "",
        "| Demo Track | Pre-Pad Duration (`s`) | Padded Ref (`s`) | Aligned `SNR_dB` | Aligned `STOI` | `ECAPA` Cosine Sim | Clone Drop | EER Verdict |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| `01_original.wav` | `{prep_orig['trimmed_duration_sec']:.2f}` | `{prep_orig['padded_duration_sec']:.2f}` | — | — | — | — | — |",
        f"| `02_shielded.wav` | `{prep_shield['trimmed_duration_sec']:.2f}` | `{prep_shield['padded_duration_sec']:.2f}` | `{eu.format_metric(qual_shield['snr_db'], '.2f')}` | `{eu.format_metric(qual_shield['stoi'], '.4f')}` | — | — | — |",
        f"| `03_clone_from_original.wav` | — | — | — | — | **`{eu.format_metric(sim_orig, '.4f')}`** | — | `{orig_verdict}` |",
        f"| `04_clone_from_shielded.wav` | — | — | — | — | **`{eu.format_metric(sim_shield, '.4f')}`** | **`{eu.format_metric(drop_shield, '+.4f')}`** | `{shield_verdict}` |",
    ]
    if prep_post is not None and qual_post is not None:
        md_lines.append(
            f"| `05_clone_post_channel.wav` | `{prep_post['trimmed_duration_sec']:.2f}` | `{prep_post['padded_duration_sec']:.2f}` | "
            f"`{eu.format_metric(qual_post['snr_db'], '.2f')}` | `{eu.format_metric(qual_post['stoi'], '.4f')}` | "
            f"**`{eu.format_metric(sim_post, '.4f')}`** | **`{eu.format_metric(drop_post, '+.4f')}`** | `{post_verdict}` |"
        )
    md_lines.extend(
        [
            "",
            "## Tallying Friend Blind Responses",
            "",
            "```bash",
            f"python phase0/build_blind_test_pack.py --output_dir {priv_dir.as_posix()} --responses_csv responses.csv",
            "```",
            "",
        ]
    )
    summary_md_path = output_dir / "demo_summary.md"
    summary_md_path.write_text("\n".join(md_lines), encoding="utf-8", newline="\n")

    eu.write_run_manifest(
        output_dir=output_dir,
        script_name="phase0/build_clean_demo_blind.py",
        args_dict={
            "orig_wav": orig_wav,
            "shielded_wav": shielded_wav,
            "post_channel_wav": post_channel_wav,
            "ref_text": norm_ref_text,
            "gen_text": norm_gen_text,
            "pad_silence_sec": pad_silence_sec,
            "max_ref_sec": max_ref_sec,
            "nfe_step": nfe_step,
            "cfg_strength": cfg_strength,
            "speed": speed,
            "seed": seed,
            "threshold_json": threshold_json,
            "output_dir": output_dir,
            "private_key_dir": priv_dir,
            "dry_run": dry_run,
        },
        extra={"speaker": speaker_id, "num_blind_samples": len(sample_names), "dry_run": dry_run},
    )

    print(f"[Clean Demo] Saved labelled tracks -> {demo_tracks_dir.resolve()}")
    print(f"[Clean Demo] Saved leak-free blind pack ({', '.join(sample_names)}) -> {blind_dir.resolve()}")
    print(f"[Clean Demo] Saved private answer key OUTSIDE blind_pack -> {key_path.resolve()}")
    return fairness_manifest


def run_dry_run() -> int:
    """
    CPU self-test verifying:
      1. `eval_utils` & `F5TTS.infer` signature bindings (with and without `seed` kwarg).
      2. `max_ref_sec=10.0` pre-padding trim guard on an 11.5s input + exact `1.0s` (`24,000` zero samples) trailing pad.
      3. `ref_text` trailing `'. '` normalization and `gen_text` single leading `' '` normalization.
      4. `answer_key.json` placed strictly OUTSIDE `blind_pack/`, zero label leaks inside `blind_pack/`,
         and 100% tally compatibility with `build_blind_test_pack.tally_responses`.
    """
    import numpy as np

    audit_bindings_for_clean_demo()

    # 1. Text normalization checks
    assert normalize_ref_text("  Namaste mera naam Heet hai  ") == "Namaste mera naam Heet hai. "
    assert normalize_ref_text("Hello this is a clean test.   ") == "Hello this is a clean test. "
    norm_g = normalize_gen_text("   Hello please verify my voice.")
    assert norm_g == " Hello please verify my voice." and not norm_g.startswith("  ")

    # 2. F5TTS.infer dynamic signature wrapper check (both with and without `seed` parameter)
    captured_calls: List[Dict[str, Any]] = []

    def _mock_infer_no_seed(ref_file, ref_text, gen_text, file_wave, nfe_step=32, cfg_strength=2.0, speed=1.0):
        captured_calls.append({"mode": "no_seed", "nfe_step": nfe_step, "cfg": cfg_strength, "speed": speed})

    def _mock_infer_with_seed(
        ref_file, ref_text, gen_text, file_wave, nfe_step=32, cfg_strength=2.0, speed=1.0, seed=None, remove_silence=False
    ):
        captured_calls.append(
            {"mode": "with_seed", "nfe_step": nfe_step, "seed": seed, "remove_silence": remove_silence}
        )

    with tempfile.TemporaryDirectory(prefix="vax_clean_demo_dryrun_") as tmp_str:
        tmp = Path(tmp_str)
        dummy_out = tmp / "dummy_out.wav"
        invoke_f5tts_fair(_mock_infer_no_seed, dummy_out, dummy_out, "Hi. ", " Hello.", 64, 2.0, 1.0, 42)
        invoke_f5tts_fair(_mock_infer_with_seed, dummy_out, dummy_out, "Hi. ", " Hello.", 64, 2.0, 1.0, 42)
        assert captured_calls[0]["nfe_step"] == 64
        assert captured_calls[1]["seed"] == 42 and captured_calls[1]["remove_silence"] is False

        # 3. Synthesize 11.5s clean/shielded/post_channel clips to test 10.0s trim + 1.0s silence pad
        sr = eu.SR_F5
        t = np.linspace(0.0, 11.5, int(11.5 * sr), endpoint=False, dtype=np.float32)
        orig_sig = (0.24 * np.sin(2.0 * math.pi * 260.0 * t)).astype(np.float32)
        rng_np = np.random.default_rng(42)
        sh_sig = np.clip(orig_sig + rng_np.standard_normal(len(orig_sig)).astype(np.float32) * 0.015, -1.0, 1.0)
        post_sig = np.clip(sh_sig * 0.96, -1.0, 1.0)

        w_orig = tmp / "pub01_real.wav"
        w_sh = tmp / "pub01_real_shielded.wav"
        w_post = tmp / "pub01_real_post_wa.wav"
        eu.write_wav_pcm16(w_orig, orig_sig, sr)
        eu.write_wav_pcm16(w_sh, sh_sig, sr)
        eu.write_wav_pcm16(w_post, post_sig, sr)

        out_dir = tmp / "clean_demo_blind"
        # Verify security guard rejects placing private_key_dir inside blind_pack/
        try:
            resolve_private_key_dir(out_dir, out_dir / "blind_pack" / "secret")
            raise AssertionError("Failed to block private_key_dir inside blind_pack/!")
        except ValueError:
            pass

        manifest = build_clean_demo_and_blind_pack(
            orig_wav=w_orig,
            shielded_wav=w_sh,
            post_channel_wav=w_post,
            raw_ref_text="  This is my exact spoken reference transcript  ",
            raw_gen_text=DEFAULT_CLEAN_DEMO_GEN_TEXT,
            pad_silence_sec=1.0,
            max_ref_sec=10.0,
            nfe_step=64,
            cfg_strength=2.0,
            speed=1.0,
            seed=42,
            threshold_json=None,
            output_dir=out_dir,
            private_key_dir=None,
            dry_run=True,
        )

        # Verify trim to 10.0s + 1.0s trailing silence = 11.0s (264,000 samples @ 24 kHz) with trailing 24,000 zeros
        padded_orig_p = out_dir / "preprocessed_refs" / "01_orig_ref_padded_24k.wav"
        padded_arr, p_sr = eu.read_wav_float32(padded_orig_p)
        assert p_sr == sr and len(padded_arr) == 11 * sr, f"Expected {11 * sr} samples, got {len(padded_arr)}"
        assert float(np.max(np.abs(padded_arr[-sr:]))) == 0.0, "Trailing 1.0s pad must be pure silence!"
        assert float(np.max(np.abs(padded_arr[:sr]))) > 0.1, "Leading speech samples missing!"
        assert manifest["preprocessing"]["orig"]["was_trimmed"] is True

        # Verify blind_pack contains ZERO answer_key.json and ZERO label leaks
        blind_dir = out_dir / "blind_pack"
        blind_files = sorted(p.name for p in blind_dir.iterdir())
        assert blind_files == [
            "FRIEND_INSTRUCTIONS.txt",
            "reference_original.wav",
            "sample_A.wav",
            "sample_B.wav",
            "sample_C.wav",
        ], f"Unexpected files inside blind_pack/: {blind_files}"

        instr_low = (blind_dir / "FRIEND_INSTRUCTIONS.txt").read_text(encoding="utf-8").lower()
        for forbidden in ("shield", "whatsapp", "youtube", "instagram", "unprotected", "clone", "03_", "04_", "05_"):
            assert forbidden not in instr_low, f"Label leak '{forbidden}' found in FRIEND_INSTRUCTIONS.txt!"

        # Verify private answer_key.json exists outside blind_pack/ and tallies cleanly via build_blind_test_pack.py
        priv_dir = tmp / "clean_demo_blind_private_key"
        key_p = priv_dir / "answer_key.json"
        assert key_p.is_file()
        resp_csv = tmp / "friend_responses.csv"
        resp_csv.write_text("rater_id,sample_A,sample_B,sample_C\nr1,Yes,No,Doubt\n", encoding="utf-8", newline="\n")
        tally = btp.tally_responses(output_dir=priv_dir, responses_csv=resp_csv)
        assert tally["num_raters"] == 1 and len(tally["results"]) == 3

        print(
            "[DRY RUN] build_clean_demo_blind.py verified (10.0s trim + 1.0s silence pad, "
            "ref/gen text boundary norm, external answer_key.json, zero blind leaks, tally compat) -> PASS"
        )
    return 0


def main() -> int:
    args = parse_args()
    if args.dry_run:
        return run_dry_run()

    missing = [
        flag
        for flag, val in (
            ("--orig_wav", args.orig_wav),
            ("--shielded_wav", args.shielded_wav),
            ("--ref_text", args.ref_text),
        )
        if val is None or (isinstance(val, str) and not val.strip())
    ]
    if missing:
        raise ValueError(f"Missing required argument(s): {', '.join(missing)}")

    build_clean_demo_and_blind_pack(
        orig_wav=args.orig_wav,
        shielded_wav=args.shielded_wav,
        post_channel_wav=args.post_channel_wav,
        raw_ref_text=str(args.ref_text),
        raw_gen_text=args.gen_text,
        pad_silence_sec=args.pad_silence_sec,
        max_ref_sec=args.max_ref_sec,
        nfe_step=args.nfe_step,
        cfg_strength=args.cfg_strength,
        speed=args.speed,
        seed=args.seed,
        threshold_json=args.threshold_json,
        output_dir=args.output_dir,
        private_key_dir=args.private_key_dir,
        dry_run=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
