#!/usr/bin/env python3
"""
Phase 0 — Gate 3: Real WhatsApp & Opus Compression Survival Evaluation.

Evaluates whether VaxMedia's black-box voice shield survives real WhatsApp voice-note
/ audio forwarding (or explicit FFmpeg libopus 16 kbps & 24 kbps simulation labeled
strictly as SIMULATED_OPUS_16K / SIMULATED_OPUS_24K — never conflated with REAL_WHATSAPP).

Sequential Tesla T4 (15 GB VRAM) Execution:
  1. Codec & Alignment Audit : ffprobe/ffmpeg metadata + FFT cross-correlation lag alignment.
  2. Stage A (F5-TTS only)   : Held-out zero-shot cloning of post-channel (and any missing
                               pre-channel baseline) clips -> free_vram().
  3. Stage B (ECAPA only)    : Held-out ECAPA-TDNN speaker similarity against clean original
                               speaker clips -> free_vram().
  4. Honest Gate 3 Verdict   : Reports exact post-channel similarity drop, protection retention %,
                               equal-SNR noise comparison, optional EER threshold ASR, and
                               explicitly prefixes simulated runs as PRELIMINARY.
"""

from __future__ import annotations

import os

# Mandatory headless Matplotlib guard BEFORE any scientific/audio imports
os.environ["MPLBACKEND"] = "Agg"

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_utils as eu  # noqa: E402

VALID_VARIANTS = {"shielded", "noise_ctrl", "orig"}
WA_MEDIA_EXTENSIONS = eu.AUDIO_EXTENSIONS | {".mp4", ".mov"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 0 Gate 3: Real WhatsApp & Opus Voice Shield Survival Benchmark."
    )
    parser.add_argument(
        "--orig_dir",
        type=Path,
        default=Path("data"),
        help="Directory containing clean original speaker clips (e.g. ap_real.ogg, jyot_real.ogg).",
    )
    parser.add_argument(
        "--gate2_dir",
        type=Path,
        default=None,
        help="Optional Gate 2 output directory (for gate2_whatsapp_ready/ WAVs and gate2_results.csv).",
    )
    parser.add_argument(
        "--wa_dir",
        type=Path,
        default=None,
        help="Directory containing real WhatsApp-forwarded .ogg/.opus/.m4a/.wav/.mp4/.mov clips.",
    )
    parser.add_argument(
        "--default_variant",
        choices=("shielded", "noise_ctrl", "orig"),
        default="shielded",
        help="Fallback variant when a WhatsApp filename (e.g. raj_wat.mp4) omits _shielded/_noise/_orig (default: shielded).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional JSON or CSV mapping WhatsApp filenames to {speaker, variant: shielded|noise_ctrl|orig}.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs") / "gate3",
        help="Output directory for gate3_audio/, gate3_codec_audit.csv, gate3_results.csv, and run_manifest.json.",
    )
    parser.add_argument(
        "--nfe_step",
        type=int,
        default=32,
        help="Held-out F5-TTS flow-matching NFE steps (default: 32).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional calibrated Gate 1 ECAPA EER threshold for Attack Success Rate (ASR %%) reporting.",
    )
    parser.add_argument(
        "--simulate_opus",
        action="store_true",
        help="Run real FFmpeg libopus 16k & 24k transcoding labeled strictly as SIMULATED_OPUS_16K / 24K.",
    )
    parser.add_argument(
        "--gen_text",
        type=str,
        default=eu.DEFAULT_BENCHMARK_TEXT,
        help="Target text synthesized by held-out F5-TTS cloner.",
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
        help="Run CPU verification of manifest parsing, xcorr lag alignment, libopus simulation, and safe_pct_metric.",
    )
    return parser.parse_args()


def normalize_variant(raw: str) -> str:
    v = raw.strip().lower()
    if v in ("shielded", "shield", "adv", "vax"):
        return "shielded"
    if v in ("noise_ctrl", "noise", "noisectrl", "control", "ctrl"):
        return "noise_ctrl"
    if v in ("orig", "original", "clean", "real"):
        return "orig"
    raise ValueError(f"Unrecognized variant '{raw}'. Expected one of: shielded, noise_ctrl, orig.")


def discover_originals(orig_dir: Path) -> Dict[str, Path]:
    """Map speaker_id -> clean original audio file in orig_dir."""
    if not orig_dir.exists():
        raise FileNotFoundError(f"--orig_dir does not exist: {orig_dir.resolve()}")

    skip_tokens = ("_shielded", "_noise_ctrl", "_clone_", "_indic_cloned", "_cloned_")
    speakers: Dict[str, Path] = {}
    for p in sorted(orig_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in eu.AUDIO_EXTENSIONS:
            continue
        if any(t in p.stem.lower() for t in skip_tokens):
            continue
        spk = p.stem.split("_")[0].lower()
        if spk not in speakers:
            speakers[spk] = p
    if not speakers:
        raise RuntimeError(f"No clean original speaker audio files found in {orig_dir.resolve()}")
    return speakers


def load_gate2_context(
    gate2_dir: Optional[Path],
) -> Tuple[Dict[Tuple[str, str], Path], Dict[str, Dict[str, float]]]:
    """
    Discover pre-WhatsApp WAVs from Gate 2 output directory and load pre-WA similarity
    baselines from gate2_results.csv if available.
    """
    pre_wavs: Dict[Tuple[str, str], Path] = {}
    baseline_sims: Dict[str, Dict[str, float]] = {}
    if gate2_dir is None:
        return pre_wavs, baseline_sims
    if not gate2_dir.exists():
        raise FileNotFoundError(f"--gate2_dir does not exist: {gate2_dir.resolve()}")

    candidate_dirs = [
        gate2_dir / "gate2_whatsapp_ready",
        gate2_dir / "audio",
        gate2_dir,
    ]
    for d in candidate_dirs:
        if not d.exists() or not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if not p.is_file() or p.suffix.lower() not in eu.AUDIO_EXTENSIONS:
                continue
            low = p.stem.lower()
            spk = low.split("_")[0]
            if low.endswith("_shielded"):
                pre_wavs.setdefault((spk, "shielded"), p)
            elif low.endswith("_noise_ctrl"):
                pre_wavs.setdefault((spk, "noise_ctrl"), p)
            elif low.endswith("_orig"):
                pre_wavs.setdefault((spk, "orig"), p)

    csv_candidates = [gate2_dir / "gate2_results.csv", gate2_dir.parent / "gate2_results.csv"]
    for csv_p in csv_candidates:
        if csv_p.exists():
            with csv_p.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    spk = str(row.get("speaker", "")).strip().lower()
                    if not spk:
                        continue
                    entry: Dict[str, float] = {}
                    for col, key in (
                        ("sim_orig", "sim_orig"),
                        ("sim_shield", "sim_pre_wa_shield"),
                        ("sim_noise", "sim_pre_wa_noise"),
                    ):
                        val_str = str(row.get(col, "")).strip()
                        if val_str:
                            try:
                                entry[key] = float(val_str)
                            except ValueError:
                                pass
                    if entry:
                        baseline_sims[spk] = entry
            break

    return pre_wavs, baseline_sims


def parse_wa_manifest(manifest_path: Path) -> Dict[str, Tuple[str, str]]:
    """
    Parse JSON or CSV manifest mapping WhatsApp filename -> (speaker, normalized_variant).
    Supports:
      - JSON dict: {"WhatsApp Audio 1.ogg": {"speaker": "jyot", "variant": "shielded"}}
      - JSON list: [{"filename": "WhatsApp Audio 1.ogg", "speaker": "jyot", "variant": "shielded"}]
      - CSV with columns: filename, speaker, variant
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"--manifest file not found: {manifest_path.resolve()}")

    mapping: Dict[str, Tuple[str, str]] = {}
    suffix = manifest_path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for fname, meta in raw.items():
                if not isinstance(meta, dict) or "speaker" not in meta or "variant" not in meta:
                    raise ValueError(f"Invalid manifest entry for '{fname}': expected {{speaker, variant}}.")
                mapping[Path(fname).name] = (
                    str(meta["speaker"]).strip().lower(),
                    normalize_variant(str(meta["variant"])),
                )
        elif isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict) or not {"filename", "speaker", "variant"} <= set(item.keys()):
                    raise ValueError("JSON list manifest items must contain 'filename', 'speaker', and 'variant'.")
                mapping[Path(str(item["filename"])).name] = (
                    str(item["speaker"]).strip().lower(),
                    normalize_variant(str(item["variant"])),
                )
        else:
            raise ValueError("JSON manifest must be an object or array of objects.")
    elif suffix == ".csv":
        with manifest_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                fname = str(row.get("filename") or row.get("file") or "").strip()
                spk = str(row.get("speaker") or "").strip().lower()
                var = str(row.get("variant") or "").strip()
                if not fname or not spk or not var:
                    raise ValueError(f"Incomplete CSV manifest row: {row}")
                mapping[Path(fname).name] = (spk, normalize_variant(var))
    else:
        raise ValueError(f"Unsupported manifest extension '{suffix}' (use .json or .csv).")

    if not mapping:
        raise ValueError(f"Manifest '{manifest_path}' contained zero entries.")
    return mapping


def discover_real_whatsapp_files(
    wa_dir: Path,
    manifest_path: Optional[Path],
    known_speakers: Dict[str, Path],
    default_variant: str = "shielded",
) -> List[Dict[str, Any]]:
    """Match real WhatsApp-forwarded files (.ogg/.opus/.m4a/.wav/.mp4/.mov) to (speaker, variant)."""
    if not wa_dir.exists():
        raise FileNotFoundError(f"--wa_dir does not exist: {wa_dir.resolve()}")

    items: List[Dict[str, Any]] = []
    if manifest_path is not None:
        manifest_map = parse_wa_manifest(manifest_path)
        for fname, (spk, variant) in sorted(manifest_map.items()):
            fpath = wa_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(
                    f"Manifest references '{fname}', which was not found in {wa_dir.resolve()}"
                )
            if spk not in known_speakers:
                raise ValueError(
                    f"Manifest speaker '{spk}' (for '{fname}') not found in --orig_dir speakers {sorted(known_speakers)}"
                )
            items.append(
                {
                    "speaker": spk,
                    "variant": variant,
                    "path": fpath,
                    "channel_source": "REAL_WHATSAPP",
                }
            )
        return items

    for p in sorted(wa_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in WA_MEDIA_EXTENSIONS:
            continue
        low = p.stem.lower()
        matched_spk: Optional[str] = None
        for spk in sorted(known_speakers.keys(), key=len, reverse=True):
            if low == spk or low.startswith(f"{spk}_") or low.startswith(f"{spk}-") or f"_{spk}_" in low:
                matched_spk = spk
                break
        if matched_spk is None:
            raise ValueError(
                f"Could not infer speaker from WhatsApp filename '{p.name}'. "
                f"Pass --manifest (JSON/CSV) or prefix filename with one of {sorted(known_speakers)}."
            )

        if "noise_ctrl" in low or "noisectrl" in low or "_noise" in low:
            variant = "noise_ctrl"
        elif "shielded" in low or "_shield" in low:
            variant = "shielded"
        elif "_orig" in low or "_clean" in low:
            variant = "orig"
        else:
            variant = normalize_variant(default_variant)
            print(
                f"[WARN] WhatsApp file '{p.name}' has no explicit variant tag (_shielded/_noise_ctrl/_orig); "
                f"defaulting to --default_variant='{variant}'. Use --manifest or rename file if this is a control/orig clip."
            )

        items.append(
            {
                "speaker": matched_spk,
                "variant": variant,
                "path": p,
                "channel_source": "REAL_WHATSAPP",
            }
        )

    if not items:
        raise RuntimeError(
            f"No supported audio/video files ({sorted(WA_MEDIA_EXTENSIONS)}) discovered in --wa_dir: {wa_dir.resolve()}"
        )
    return items


def extract_audio_pcm16_wav(
    src: Path,
    dst: Path,
    sample_rate: int = eu.SR_ECAPA,
    ffmpeg_bin: Optional[str] = None,
) -> Path:
    """
    Reliably extract mono 16-bit PCM WAV from any audio or video container (.mp4/.mov/.ogg/.m4a/...)
    using `-vn -ac 1 -ar <sr> -c:a pcm_s16le` (avoids `-c:a copy` container mismatch exit code 234).
    """
    if not src.exists():
        raise FileNotFoundError(f"Source media file does not exist: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    ff = ffmpeg_bin or eu.find_ffmpeg()
    if ff:
        subprocess.check_call(
            [
                ff,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(src),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-c:a",
                "pcm_s16le",
                str(dst),
            ]
        )
        if not dst.exists() or dst.stat().st_size == 0:
            raise RuntimeError(f"FFmpeg audio extraction produced empty output for '{src.name}' -> {dst}")
        return dst
    return eu.convert_to_wav(src, dst, sample_rate=sample_rate, ffmpeg_bin=None)


def generate_simulated_opus_files(
    pre_wavs: Dict[Tuple[str, str], Path],
    known_speakers: Dict[str, Path],
    sim_dir: Path,
    ffmpeg_bin: str,
) -> List[Dict[str, Any]]:
    """
    Transcode pre-channel shielded & noise_ctrl WAVs through real FFmpeg libopus at
    16 kbps (VoIP voice-note profile) and 24 kbps (audio profile).
    Labels channel_source strictly as SIMULATED_OPUS_16K and SIMULATED_OPUS_24K.
    """
    sim_dir.mkdir(parents=True, exist_ok=True)
    profiles = (
        ("SIMULATED_OPUS_16K", "16k", "voip"),
        ("SIMULATED_OPUS_24K", "24k", "audio"),
    )
    items: List[Dict[str, Any]] = []

    for spk in sorted(known_speakers.keys()):
        for variant in ("shielded", "noise_ctrl"):
            src = pre_wavs.get((spk, variant))
            if src is None:
                continue
            for channel_label, bitrate, app_mode in profiles:
                out_ogg = sim_dir / f"{spk}_{variant}_{bitrate}.ogg"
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
                    "48000",
                    "-c:a",
                    "libopus",
                    "-b:a",
                    bitrate,
                    "-vbr",
                    "on",
                    "-application",
                    app_mode,
                    str(out_ogg),
                ]
                subprocess.check_call(cmd)
                if not out_ogg.exists() or out_ogg.stat().st_size == 0:
                    raise RuntimeError(f"FFmpeg libopus simulation failed to create {out_ogg}")
                items.append(
                    {
                        "speaker": spk,
                        "variant": variant,
                        "path": out_ogg,
                        "channel_source": channel_label,
                    }
                )

    if not items:
        raise RuntimeError(
            "Cannot run --simulate_opus because no pre-WhatsApp shielded WAVs were found. "
            "Provide --gate2_dir pointing to Gate 2 outputs."
        )
    return items


def run_dry_run_self_tests(tmp_dir: Path, ffmpeg_bin: Optional[str] = None) -> None:
    """Deterministic unit checks for manifest parser, xcorr lag alignment, safe_pct_metric, and .mp4 extraction."""
    import math
    import numpy as np

    # 1. Verify align_signals_xcorr recovers an exact injected 32.5 ms codec delay
    sr = 16000
    lag_true_samples = int(0.0325 * sr)  # 520 samples = 32.5 ms
    rng = np.random.default_rng(42)
    ref = rng.standard_normal(sr * 2).astype(np.float32) * 0.25
    delayed = np.concatenate([np.zeros(lag_true_samples, dtype=np.float32), ref])
    r_al, d_al, lag_ms = eu.align_signals_xcorr(ref, delayed, sr=sr, max_shift_ms=80.0)
    if abs(lag_ms - 32.5) > 0.1 or len(r_al) != len(d_al):
        raise AssertionError(f"align_signals_xcorr self-test failed: expected 32.5 ms, got {lag_ms:.3f} ms")

    # 2. Verify safe_pct_metric guards zero, small, and negative baseline drops
    val_zero, st_zero = eu.safe_pct_metric(0.10, 0.0, min_abs_denom=0.05)
    val_neg, st_neg = eu.safe_pct_metric(0.05, -0.02, min_abs_denom=0.05)
    val_ok, st_ok = eu.safe_pct_metric(0.12, 0.20, min_abs_denom=0.05)
    if val_zero is not None or "too small" not in st_zero:
        raise AssertionError("safe_pct_metric failed zero-denominator guard.")
    if val_neg is not None or "too small" not in st_neg:
        raise AssertionError("safe_pct_metric failed negative-denominator guard.")
    if val_ok is None or abs(val_ok - 60.0) > 1e-5 or st_ok != "OK":
        raise AssertionError(f"safe_pct_metric failed valid calculation: got {val_ok}, {st_ok}")

    # 3. Verify JSON & CSV manifest parsing
    sample_json = tmp_dir / "manifest_test.json"
    sample_json.write_text(
        json.dumps({"WhatsApp Audio 2026-12-23.ogg": {"speaker": "jyot", "variant": "shielded"}}),
        encoding="utf-8",
    )
    parsed = parse_wa_manifest(sample_json)
    if parsed.get("WhatsApp Audio 2026-12-23.ogg") != ("jyot", "shielded"):
        raise AssertionError(f"Manifest JSON self-test failed: {parsed}")

    # 4. Verify .mp4 container discovery, --default_variant fallback, and 16 kHz PCM16 extraction
    if ffmpeg_bin:
        mp4_dir = tmp_dir / "wa_mp4_test"
        mp4_dir.mkdir(parents=True, exist_ok=True)
        tone_wav = tmp_dir / "tone_1s.wav"
        t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
        eu.write_wav_pcm16(tone_wav, 0.2 * np.sin(2.0 * math.pi * 440.0 * t), sr)
        test_mp4 = mp4_dir / "raj_wat.mp4"
        subprocess.check_call(
            [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:r=10:d=1",
                "-i",
                str(tone_wav),
                "-c:v",
                "mpeg4",
                "-c:a",
                "aac",
                "-b:a",
                "64k",
                "-shortest",
                str(test_mp4),
            ]
        )
        found_mp4 = discover_real_whatsapp_files(
            wa_dir=mp4_dir,
            manifest_path=None,
            known_speakers={"raj": tone_wav},
            default_variant="shielded",
        )
        if len(found_mp4) != 1 or found_mp4[0]["speaker"] != "raj" or found_mp4[0]["variant"] != "shielded":
            raise AssertionError(f".mp4 discovery self-test failed: {found_mp4}")
        ext_wav = extract_audio_pcm16_wav(test_mp4, tmp_dir / "raj_wat_16k.wav", eu.SR_ECAPA, ffmpeg_bin)
        arr_ext, sr_ext = eu.read_wav_float32(ext_wav)
        if sr_ext != eu.SR_ECAPA or len(arr_ext) < eu.SR_ECAPA // 2:
            raise AssertionError(f".mp4 PCM16 extraction self-test failed: sr={sr_ext}, len={len(arr_ext)}")

    print(
        "[DRY RUN] Self-tests passed: xcorr lag (32.50 ms exact), safe_pct_metric guards, "
        "manifest parser, and .mp4 -> 16 kHz pcm_s16le extraction."
    )


def synthesize_dryrun_pre_wavs(
    known_speakers: Dict[str, Path],
    tmp_dir: Path,
    ffmpeg_bin: Optional[str],
) -> Dict[Tuple[str, str], Path]:
    """Create deterministic test pre-channel WAVs in tmp_dir when running --dry_run without Gate 2 outputs."""
    import numpy as np

    pre_wavs: Dict[Tuple[str, str], Path] = {}
    rng = np.random.default_rng(42)
    for spk, orig_p in sorted(known_speakers.items()):
        w24 = eu.convert_to_wav(orig_p, tmp_dir / f"{spk}_orig_24k.wav", eu.SR_F5, ffmpeg_bin)
        arr, sr = eu.read_wav_float32(w24)
        pert = (rng.standard_normal(len(arr)).astype(np.float32)) * 0.004
        sh_p = tmp_dir / f"{spk}_real_shielded.wav"
        ns_p = tmp_dir / f"{spk}_real_noise_ctrl.wav"
        eu.write_wav_pcm16(sh_p, np.clip(arr + pert, -1.0, 1.0), sr)
        eu.write_wav_pcm16(ns_p, np.clip(arr - pert, -1.0, 1.0), sr)
        pre_wavs[(spk, "orig")] = w24
        pre_wavs[(spk, "shielded")] = sh_p
        pre_wavs[(spk, "noise_ctrl")] = ns_p
    return pre_wavs


def print_gate3_verdict(
    result_rows: List[Dict[str, Any]],
    threshold: Optional[float],
    dry_run: bool,
) -> None:
    if dry_run:
        print("\n[DRY RUN] Skipping held-out F5-TTS/ECAPA inference (zero fake similarity scores emitted).")
        print("[DRY RUN] Gate 3 codec audit, lag alignment, and output pipeline -> PASS")
        return

    sources = sorted({str(r["channel_source"]) for r in result_rows})
    has_real_wa = "REAL_WHATSAPP" in sources
    eval_source = "REAL_WHATSAPP" if has_real_wa else sources[0]
    target_rows = [
        r for r in result_rows if r["channel_source"] == eval_source and r["variant"] == "shielded"
    ]
    if not target_rows:
        raise RuntimeError(f"No 'shielded' variant rows found for channel_source={eval_source} to form verdict.")

    drops = [float(r["post_wa_drop"]) for r in target_rows if isinstance(r.get("post_wa_drop"), (int, float))]
    net_gains = [
        float(r["net_gain_vs_noise"])
        for r in target_rows
        if isinstance(r.get("net_gain_vs_noise"), (int, float))
    ]
    retentions = [
        float(r["protection_retention_pct"])
        for r in target_rows
        if isinstance(r.get("protection_retention_pct"), (int, float))
    ]
    stois = [float(r["stoi_vs_orig"]) for r in target_rows if isinstance(r.get("stoi_vs_orig"), (int, float))]

    avg_drop = sum(drops) / max(len(drops), 1)
    avg_net_gain = (sum(net_gains) / len(net_gains)) if net_gains else None
    avg_ret = (sum(retentions) / len(retentions)) if retentions else None
    avg_stoi = (sum(stois) / len(stois)) if stois else None

    asr_orig_pct: Optional[float] = None
    asr_wa_pct: Optional[float] = None
    asr_rel_drop_pct: Optional[float] = None
    if threshold is not None:
        orig_hits = [1.0 if float(r["sim_orig"]) >= threshold else 0.0 for r in target_rows]
        wa_hits = [1.0 if float(r["sim_post_channel"]) >= threshold else 0.0 for r in target_rows]
        asr_orig_pct = 100.0 * sum(orig_hits) / max(len(orig_hits), 1)
        asr_wa_pct = 100.0 * sum(wa_hits) / max(len(wa_hits), 1)
        if asr_orig_pct > 0.0:
            asr_rel_drop_pct = ((asr_orig_pct - asr_wa_pct) / asr_orig_pct) * 100.0

    prefix = "" if has_real_wa else "PRELIMINARY (SIMULATED OPUS ONLY — NOT REAL WHATSAPP PROOF): "
    print("\n==================== GATE 3 HONEST VERDICT ====================")
    print(f"  Evaluated Channel Source         : {eval_source} ({len(target_rows)} speaker(s))")
    print(f"  Avg Post-Channel Clone Drop      : {avg_drop:+.4f}  (target >= +0.0800)")
    print(
        f"  Avg Protection Retention %%       : "
        f"{f'{avg_ret:.1f}%' if avg_ret is not None else 'N/A (pre-WA baseline absent or drop < 0.05)'}"
    )
    print(
        f"  Avg Net Gain vs Post-WA Noise    : "
        f"{f'{avg_net_gain:+.4f} (target >= +0.0500)' if avg_net_gain is not None else 'N/A (no post-channel noise_ctrl provided)'}"
    )
    print(f"  Avg Aligned STOI vs Clean Orig   : {f'{avg_stoi:.4f}' if avg_stoi is not None else 'N/A'}")
    if threshold is not None:
        print(
            f"  Calibrated ASR @ thr={threshold:.3f}       : orig={asr_orig_pct:.1f}% -> post-WA={asr_wa_pct:.1f}% "
            f"(rel drop={f'{asr_rel_drop_pct:.1f}%' if asr_rel_drop_pct is not None else 'N/A'})"
        )

    drop_pass = (avg_drop >= 0.08) or (asr_rel_drop_pct is not None and asr_rel_drop_pct >= 50.0)
    noise_pass = (avg_net_gain is None) or (avg_net_gain >= 0.05)

    if drop_pass and noise_pass:
        verdict = f"{prefix}PASS"
        detail = "Shield survived lossy Opus/WhatsApp framing with meaningful speaker-clone degradation."
    elif avg_drop >= 0.04:
        verdict = f"{prefix}WEAK / PARTIAL"
        detail = (
            "Partial shield effect survived compression, but post-channel clone drop or noise margin is below "
            "deployment threshold. Do NOT claim reliable WhatsApp protection without tuning EOT Opus bitrates."
        )
    else:
        verdict = f"{prefix}FAIL -> PIVOT RECOMMENDED (EXPOSURE AUDIT + FAMILY SAFE-WORD)"
        detail = (
            f"Opus/WhatsApp compression stripped most adversarial protection (avg_drop={avg_drop:+.4f}). "
            "Pivot product defense toward Voice Exposure Auditing + Family Safe-Word verification."
        )

    print(f"  VERDICT                          : {verdict}")
    print(f"  Interpretation                   : {detail}")
    print("===============================================================")


def main() -> int:
    args = parse_args()
    eu.apply_compat_shims()
    eu.seed_everything(args.seed)

    import torch

    device = "cuda" if (torch.cuda.is_available() and not args.dry_run) else "cpu"
    ffmpeg_bin = eu.find_ffmpeg()

    print("=== Phase 0 Gate 3: WhatsApp / Opus Compression Survival Benchmark ===")
    print(f"Device       : {device} | Dry-run: {args.dry_run} | Seed: {args.seed}")
    print(f"FFmpeg       : {ffmpeg_bin or 'NOT FOUND'}")

    if args.wa_dir is None and not args.simulate_opus and not args.dry_run:
        raise ValueError(
            "Must supply --wa_dir (for real WhatsApp clips) and/or --simulate_opus (for FFmpeg libopus test)."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    audio_out_dir = args.output_dir / "gate3_audio"
    audio_out_dir.mkdir(parents=True, exist_ok=True)

    known_speakers = discover_originals(args.orig_dir)
    print(f"Originals    : {len(known_speakers)} speaker(s) -> {', '.join(sorted(known_speakers))}")

    pre_wavs, gate2_sims = load_gate2_context(args.gate2_dir)

    with tempfile.TemporaryDirectory(prefix="vax_gate3_") as tmp_str:
        tmp_dir = Path(tmp_str)
        if args.dry_run:
            run_dry_run_self_tests(tmp_dir, ffmpeg_bin=ffmpeg_bin)
            if not pre_wavs and args.wa_dir is None:
                pre_wavs = synthesize_dryrun_pre_wavs(known_speakers, tmp_dir, ffmpeg_bin)

        post_items: List[Dict[str, Any]] = []
        if args.wa_dir is not None:
            post_items.extend(
                discover_real_whatsapp_files(
                    args.wa_dir,
                    args.manifest,
                    known_speakers,
                    default_variant=args.default_variant,
                )
            )

        if args.simulate_opus or (args.dry_run and not post_items):
            if not ffmpeg_bin:
                raise RuntimeError("FFmpeg with libopus is required for --simulate_opus, but ffmpeg was not found.")
            sim_dir = audio_out_dir / "simulated_opus"
            post_items.extend(generate_simulated_opus_files(pre_wavs, known_speakers, sim_dir, ffmpeg_bin))

        if not post_items:
            raise RuntimeError("Zero post-channel audio clips found to evaluate.")

        # -----------------------------------------------------------------
        # Step 1: Codec Metadata Probe & Cross-Correlation Lag Alignment
        # -----------------------------------------------------------------
        orig_24k_map: Dict[str, Path] = {}
        for spk, orig_p in known_speakers.items():
            orig_24k_map[spk] = eu.convert_to_wav(
                orig_p, audio_out_dir / f"{spk}_orig_24k.wav", eu.SR_F5, ffmpeg_bin
            )

        audit_rows: List[Dict[str, Any]] = []
        audit_table: List[List[str]] = []

        for idx, item in enumerate(post_items):
            spk = item["speaker"]
            variant = item["variant"]
            src_p: Path = item["path"]
            ch_src = item["channel_source"]

            meta = eu.probe_audio_metadata(src_p)
            extracted_16k = extract_audio_pcm16_wav(
                src_p,
                audio_out_dir / f"{spk}_{variant}_{ch_src.lower()}_{idx}_16k.wav",
                eu.SR_ECAPA,
                ffmpeg_bin,
            )
            if src_p.suffix.lower() != ".wav":
                print(
                    f"[Extract] {src_p.name} (container={src_p.suffix.lower()}, codec={meta['codec']}, "
                    f"sr={meta['sample_rate']} Hz, kbps={meta['bitrate_kbps']}, dur={meta['duration_sec']}s) "
                    f"-> {extracted_16k.name} (16 kHz mono pcm_s16le)"
                )
            decoded_wav = eu.convert_to_wav(
                extracted_16k,
                audio_out_dir / f"{spk}_{variant}_{ch_src.lower()}_{idx}_24k.wav",
                eu.SR_F5,
                ffmpeg_bin,
            )
            item["decoded_16k_wav"] = extracted_16k
            item["decoded_24k_wav"] = decoded_wav

            deg_arr, _ = eu.read_wav_float32(decoded_wav)
            orig_arr, _ = eu.read_wav_float32(orig_24k_map[spk])
            q_vs_orig = eu.compute_audio_quality(orig_arr, deg_arr, sr=eu.SR_F5)

            pre_ref_path = pre_wavs.get((spk, variant))
            q_vs_pre: Dict[str, Optional[float]] = {"snr_db": None, "stoi": None, "lag_ms": None, "rms_db_diff": None}
            if pre_ref_path is not None and pre_ref_path.exists():
                pre_24k = eu.convert_to_wav(
                    pre_ref_path, tmp_dir / f"pre_{spk}_{variant}_24k.wav", eu.SR_F5, ffmpeg_bin
                )
                pre_arr, _ = eu.read_wav_float32(pre_24k)
                q_vs_pre = eu.compute_audio_quality(pre_arr, deg_arr, sr=eu.SR_F5)

            item["meta"] = meta
            item["q_vs_orig"] = q_vs_orig
            item["q_vs_pre"] = q_vs_pre

            lag_used = q_vs_pre["lag_ms"] if q_vs_pre["lag_ms"] is not None else q_vs_orig["lag_ms"]
            snr_pre_val = q_vs_pre["snr_db"]
            audit_rows.append(
                {
                    "speaker": spk,
                    "variant": variant,
                    "channel_source": ch_src,
                    "file": src_p.name,
                    "codec": meta["codec"],
                    "sample_rate": meta["sample_rate"],
                    "channels": meta["channels"],
                    "bitrate_kbps": meta["bitrate_kbps"],
                    "duration_sec": meta["duration_sec"],
                    "lag_ms": round(float(lag_used), 3) if lag_used is not None else "",
                    "snr_vs_pre_wa_db": round(float(snr_pre_val), 3) if snr_pre_val is not None else "",
                    "snr_vs_orig_db": round(float(q_vs_orig["snr_db"]), 3)
                    if q_vs_orig["snr_db"] is not None
                    else "",
                    "stoi_vs_orig": round(float(q_vs_orig["stoi"]), 4) if q_vs_orig["stoi"] is not None else "",
                    "rms_db_diff_vs_orig": round(float(q_vs_orig["rms_db_diff"]), 3)
                    if q_vs_orig["rms_db_diff"] is not None
                    else "",
                }
            )
            audit_table.append(
                [
                    spk,
                    variant,
                    ch_src,
                    str(meta["codec"]),
                    eu.format_metric(meta["bitrate_kbps"], ".1f"),
                    eu.format_metric(meta["duration_sec"], ".2f"),
                    eu.format_metric(lag_used, ".2f"),
                    eu.format_metric(snr_pre_val, ".2f"),
                    eu.format_metric(q_vs_orig["stoi"], ".4f"),
                ]
            )

        eu.print_ascii_table(
            title="=== Gate 3 Post-Channel Codec & Alignment Audit ===",
            headers=["speaker", "variant", "channel_source", "codec", "kbps", "dur_s", "lag_ms", "SNR_pre", "STOI_orig"],
            rows=audit_table,
            left_align_cols=4,
        )

        audit_csv = args.output_dir / "gate3_codec_audit.csv"
        with audit_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
            writer.writeheader()
            writer.writerows(audit_rows)

        # -----------------------------------------------------------------
        # Step 2 (Stage A & B): Held-Out F5-TTS Cloning -> Held-Out ECAPA
        # -----------------------------------------------------------------
        sim_orig_map: Dict[str, Optional[float]] = {}
        sim_pre_shield_map: Dict[str, Optional[float]] = {}
        sim_pre_noise_map: Dict[str, Optional[float]] = {}

        for spk in known_speakers:
            g2 = gate2_sims.get(spk, {})
            sim_orig_map[spk] = g2.get("sim_orig")
            sim_pre_shield_map[spk] = g2.get("sim_pre_wa_shield")
            sim_pre_noise_map[spk] = g2.get("sim_pre_wa_noise")

        if not args.dry_run:
            # Stage A: Held-out F5-TTS ONLY
            print(f"\n=== Stage A: Held-Out F5-TTS Zero-Shot Cloner (nfe_step={args.nfe_step}) ===")
            tts = eu.load_f5tts_cloner(device=device)
            orig_clone_map: Dict[str, Path] = {}
            pre_shield_clone_map: Dict[str, Path] = {}

            for spk, orig_p in sorted(known_speakers.items()):
                ref_txt = eu.read_sidecar_transcript(orig_p)
                if sim_orig_map.get(spk) is None:
                    c_orig = audio_out_dir / f"{spk}_orig_clone.wav"
                    print(f"[F5-TTS] Baseline clean clone for '{spk}' -> {c_orig.name}")
                    eu.clone_with_f5tts(tts, orig_24k_map[spk], c_orig, args.gen_text, ref_txt, args.nfe_step)
                    orig_clone_map[spk] = c_orig

                pre_sh_wav = pre_wavs.get((spk, "shielded"))
                if sim_pre_shield_map.get(spk) is None and pre_sh_wav is not None:
                    pre_24k = eu.convert_to_wav(pre_sh_wav, audio_out_dir / f"{spk}_pre_wa_shield_24k.wav", eu.SR_F5, ffmpeg_bin)
                    c_pre = audio_out_dir / f"{spk}_pre_wa_shield_clone.wav"
                    print(f"[F5-TTS] Pre-WA shielded clone for '{spk}' -> {c_pre.name}")
                    eu.clone_with_f5tts(tts, pre_24k, c_pre, args.gen_text, ref_txt, args.nfe_step)
                    pre_shield_clone_map[spk] = c_pre

            for idx, item in enumerate(post_items):
                spk = item["speaker"]
                variant = item["variant"]
                ch_src = item["channel_source"].lower()
                ref_txt = eu.read_sidecar_transcript(known_speakers[spk])
                c_post = audio_out_dir / f"{spk}_{variant}_{ch_src}_{idx}_clone.wav"
                print(f"[F5-TTS] Post-channel clone ({spk} | {variant} | {item['channel_source']}) -> {c_post.name}")
                eu.clone_with_f5tts(tts, item["decoded_24k_wav"], c_post, args.gen_text, ref_txt, args.nfe_step)
                item["post_clone_wav"] = c_post

            del tts
            eu.free_vram(stage_label="Gate 3 Stage A (F5-TTS)")

            # Stage B: Held-out ECAPA-TDNN ONLY
            print("\n=== Stage B: Held-Out ECAPA-TDNN Speaker Verifier ===")
            classifier = eu.load_ecapa_verifier(device=device)
            orig_embs: Dict[str, Any] = {}
            for spk in sorted(known_speakers):
                orig_embs[spk] = eu.extract_ecapa_embedding(
                    classifier, orig_24k_map[spk], tmp_dir, ffmpeg_bin, device
                )
                if spk in orig_clone_map:
                    c_emb = eu.extract_ecapa_embedding(
                        classifier, orig_clone_map[spk], tmp_dir, ffmpeg_bin, device
                    )
                    sim_orig_map[spk] = eu.ecapa_cosine(orig_embs[spk], c_emb)
                if spk in pre_shield_clone_map:
                    pre_emb = eu.extract_ecapa_embedding(
                        classifier, pre_shield_clone_map[spk], tmp_dir, ffmpeg_bin, device
                    )
                    sim_pre_shield_map[spk] = eu.ecapa_cosine(orig_embs[spk], pre_emb)

            for item in post_items:
                spk = item["speaker"]
                post_emb = eu.extract_ecapa_embedding(
                    classifier, item["post_clone_wav"], tmp_dir, ffmpeg_bin, device
                )
                item["sim_post_channel"] = eu.ecapa_cosine(orig_embs[spk], post_emb)

            del classifier
            eu.free_vram(stage_label="Gate 3 Stage B (ECAPA-TDNN)")

        # -----------------------------------------------------------------
        # Step 3: Aggregate Post-Channel Retention & Noise-Control Margins
        # -----------------------------------------------------------------
        post_noise_lookup: Dict[Tuple[str, str], float] = {}
        for item in post_items:
            if item["variant"] == "noise_ctrl" and isinstance(item.get("sim_post_channel"), (int, float)):
                post_noise_lookup[(item["speaker"], item["channel_source"])] = float(item["sim_post_channel"])

        result_rows: List[Dict[str, Any]] = []
        summary_table: List[List[str]] = []

        for item in post_items:
            spk = item["speaker"]
            variant = item["variant"]
            ch_src = item["channel_source"]
            sim_orig = sim_orig_map.get(spk)
            if variant == "shielded":
                sim_pre_ref = sim_pre_shield_map.get(spk)
            elif variant == "noise_ctrl":
                sim_pre_ref = sim_pre_noise_map.get(spk)
            else:
                sim_pre_ref = sim_orig
            sim_post = item.get("sim_post_channel")

            pre_drop = (sim_orig - sim_pre_ref) if (sim_orig is not None and sim_pre_ref is not None) else None
            post_drop = (sim_orig - sim_post) if (sim_orig is not None and sim_post is not None) else None

            ret_pct, ret_status = eu.safe_pct_metric(post_drop, pre_drop, min_abs_denom=0.05)

            net_gain: Optional[float] = None
            sim_wa_noise = post_noise_lookup.get((spk, ch_src))
            if variant == "shielded" and sim_orig is not None and sim_post is not None and sim_wa_noise is not None:
                net_gain = (sim_orig - sim_post) - (sim_orig - sim_wa_noise)

            q_orig = item["q_vs_orig"]
            q_pre = item["q_vs_pre"]
            meta = item["meta"]

            attack_success: Optional[int] = None
            if args.threshold is not None and sim_post is not None:
                attack_success = 1 if float(sim_post) >= float(args.threshold) else 0

            row: Dict[str, Any] = {
                "speaker": spk,
                "variant": variant,
                "channel_source": ch_src,
                "post_file": item["path"].name,
                "codec": meta["codec"],
                "bitrate_kbps": meta["bitrate_kbps"] if meta["bitrate_kbps"] is not None else "",
                "lag_ms": round(float(q_pre["lag_ms"] if q_pre["lag_ms"] is not None else q_orig["lag_ms"]), 3),
                "snr_vs_pre_wa_db": round(float(q_pre["snr_db"]), 3) if q_pre["snr_db"] is not None else "",
                "snr_vs_orig_db": round(float(q_orig["snr_db"]), 3) if q_orig["snr_db"] is not None else "",
                "stoi_vs_orig": round(float(q_orig["stoi"]), 4) if q_orig["stoi"] is not None else "",
                "rms_db_diff_vs_orig": round(float(q_orig["rms_db_diff"]), 3)
                if q_orig["rms_db_diff"] is not None
                else "",
                "sim_orig": round(float(sim_orig), 5) if sim_orig is not None else "",
                "sim_pre_wa_shield": round(float(sim_pre_ref), 5) if sim_pre_ref is not None else "",
                "sim_post_channel": round(float(sim_post), 5) if sim_post is not None else "",
                "pre_wa_drop": round(float(pre_drop), 5) if pre_drop is not None else "",
                "post_wa_drop": round(float(post_drop), 5) if post_drop is not None else "",
                "protection_retention_pct": round(float(ret_pct), 2) if ret_pct is not None else "",
                "retention_status": ret_status,
                "net_gain_vs_noise": round(float(net_gain), 5) if net_gain is not None else "",
                "attack_success_at_thr": attack_success if attack_success is not None else "",
            }
            result_rows.append(row)
            summary_table.append(
                [
                    spk,
                    variant,
                    ch_src,
                    eu.format_metric(sim_orig, ".4f"),
                    eu.format_metric(sim_pre_ref, ".4f"),
                    eu.format_metric(sim_post, ".4f"),
                    eu.format_metric(post_drop, "+.4f"),
                    f"{ret_pct:.1f}%" if ret_pct is not None else ret_status,
                    eu.format_metric(net_gain, "+.4f"),
                ]
            )

        eu.print_ascii_table(
            title="=== Gate 3 WhatsApp / Opus Clone Similarity Summary ===",
            headers=[
                "speaker",
                "variant",
                "channel_source",
                "sim_orig",
                "sim_pre_sh",
                "sim_post",
                "post_drop",
                "retention",
                "net_vs_noise",
            ],
            rows=summary_table,
            left_align_cols=3,
        )

        results_csv = args.output_dir / "gate3_results.csv"
        with results_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(result_rows[0].keys()))
            writer.writeheader()
            writer.writerows(result_rows)

        manifest_out = eu.write_run_manifest(
            output_dir=args.output_dir,
            script_name="phase0/gate3_whatsapp_eval.py",
            args_dict=vars(args),
            extra={
                "channel_sources_evaluated": sorted({str(r["channel_source"]) for r in result_rows}),
                "num_evaluated_clips": len(result_rows),
            },
        )
        print(f"Saved Codec Audit CSV : {audit_csv.resolve()}")
        print(f"Saved Gate 3 Results  : {results_csv.resolve()}")
        print(f"Saved Run Manifest    : {manifest_out.resolve()}")

        print_gate3_verdict(result_rows=result_rows, threshold=args.threshold, dry_run=args.dry_run)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
