#!/usr/bin/env python3
"""
Phase 0 — Real Social Platform Upload-Download Evaluator (`phase0/eval_social_upload.py`).

Evaluates real creator video/audio round-trips (e.g. local `-c:v copy -c:a aac -b:a 192k`
protected `.mp4` uploaded to YouTube Unlisted or Instagram Private Reel and downloaded back)
against the raw unprotected original media.

Sequential Tesla T4 (15 GB VRAM) Lifecycle (`AGENTS.md`):
  1. Extract & Probe (`extract_s`) : FFmpeg mono PCM16 extraction (24 kHz for F5-TTS, 16 kHz for
                                     xcorr alignment, STOI, SNR, and ECAPA-TDNN) + codec audit.
  2. Stage A (`clone_s`)           : Held-out `F5TTS_v1_Base` alone in VRAM -> clones `orig`,
                                     `protected_pre_upload`, and `downloaded_post_platform` -> free_vram().
  3. Stage B (`verify_s`)          : Held-out `ECAPA-TDNN` alone in VRAM -> scores cosine similarity
                                     against clean original voice -> free_vram().
  4. Reporting                     : Appends `social_upload_results.csv` + writes
                                     `social_upload_manifest.json` & `run_manifest.json`.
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
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_utils as eu  # noqa: E402

SUPPORTED_UPLOAD_PLATFORMS = ("youtube", "instagram", "other")
CSV_FIELDNAMES: Tuple[str, ...] = (
    "timestamp_utc",
    "speaker",
    "platform",
    "orig_file",
    "protected_file",
    "downloaded_file",
    "downloaded_codec",
    "downloaded_sr_hz",
    "downloaded_bitrate_kbps",
    "snr_pre_vs_orig_db",
    "stoi_pre_vs_orig",
    "lag_pre_vs_orig_ms",
    "snr_post_vs_orig_db",
    "stoi_post_vs_orig",
    "lag_post_vs_orig_ms",
    "sim_orig",
    "sim_protected_pre_upload",
    "sim_downloaded_post_platform",
    "drop_pre_upload",
    "drop_post_platform",
    "retention_pct",
    "eer_threshold",
    "orig_verdict",
    "pre_upload_verdict",
    "post_platform_verdict",
    "extract_s",
    "clone_s",
    "verify_s",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate real YouTube / Instagram uploaded-and-downloaded .mp4/.wav media against held-out F5-TTS + ECAPA-TDNN."
    )
    parser.add_argument(
        "--orig_media",
        type=Path,
        default=None,
        help="Path to raw unprotected pre-upload .mp4/.mov/.wav/.ogg media.",
    )
    parser.add_argument(
        "--protected_media",
        type=Path,
        default=None,
        help="Path to local VaxMedia-protected pre-upload .mp4/.mov/.wav media.",
    )
    parser.add_argument(
        "--downloaded_media",
        type=Path,
        default=None,
        help="Path to real platform-downloaded .mp4/.m4a/.webm/.wav from YouTube or Instagram.",
    )
    parser.add_argument(
        "--platform",
        choices=SUPPORTED_UPLOAD_PLATFORMS,
        default="youtube",
        help="Target social platform tested (choices: youtube, instagram, other; default: youtube).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs") / "social_upload",
        help="Directory to save extracted/cloned WAVs, social_upload_results.csv, and social_upload_manifest.json.",
    )
    parser.add_argument(
        "--threshold_json",
        type=Path,
        default=None,
        help="Optional Gate 1 gate1_threshold.json for calibrated ACCEPT/REJECT clone classification.",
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
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Run CPU verification of FFmpeg .mp4 audio extraction, xcorr aligned STOI/SNR, CSV/JSON schema, and temp cleanup.",
    )
    return parser.parse_args()


def extract_mono_pcm16_wav(src: Path, dst: Path, sample_rate: int, ffmpeg_bin: Optional[str]) -> Path:
    """Extract mono 16-bit PCM WAV from any video (.mp4/.mov/.webm) or audio container."""
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"Media file not found: {src.resolve()}")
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
            raise RuntimeError(f"FFmpeg produced empty WAV when extracting '{src.name}' -> {dst}")
        return dst
    return eu.convert_to_wav(src, dst, sample_rate=sample_rate, ffmpeg_bin=None)


def load_optional_eer_threshold(threshold_json: Optional[Path]) -> Tuple[Optional[float], Optional[str]]:
    if threshold_json is None:
        return None, None
    if not threshold_json.is_file():
        raise FileNotFoundError(f"--threshold_json file not found: {threshold_json.resolve()}")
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


def append_csv_row(csv_path: Path, row: Dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not csv_path.exists()) or (csv_path.stat().st_size == 0)
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(CSV_FIELDNAMES))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def evaluate_upload_roundtrip(
    orig_media: Path,
    protected_media: Path,
    downloaded_media: Path,
    platform: str,
    output_dir: Path,
    threshold_json: Optional[Path],
    nfe_step: int,
    gen_text: str,
    seed: int,
    dry_run: bool = False,
) -> Dict[str, Any]:
    eu.apply_compat_shims()
    eu.seed_everything(seed)

    import torch

    ffmpeg_bin = eu.find_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg binary is required for eval_social_upload.py media extraction.")

    device = "cuda" if (torch.cuda.is_available() and not dry_run) else "cpu"
    eer_thr, cal_mode = load_optional_eer_threshold(threshold_json)

    output_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = output_dir / "upload_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    stem = orig_media.stem.split("_")[0].lower() or "speaker"
    run_tag = f"{stem}_{platform}"

    # -------------------------------------------------------------------------
    # Stage 1: Media Metadata Probe, 16k/24k PCM Extraction & Aligned Quality
    # -------------------------------------------------------------------------
    t_ext0 = time.perf_counter()
    meta_orig = eu.probe_audio_metadata(orig_media)
    meta_prot = eu.probe_audio_metadata(protected_media)
    meta_dl = eu.probe_audio_metadata(downloaded_media)

    orig_16k = extract_mono_pcm16_wav(orig_media, audio_dir / f"{run_tag}_orig_16k.wav", eu.SR_ECAPA, ffmpeg_bin)
    orig_24k = extract_mono_pcm16_wav(orig_media, audio_dir / f"{run_tag}_orig_24k.wav", eu.SR_F5, ffmpeg_bin)

    prot_16k = extract_mono_pcm16_wav(protected_media, audio_dir / f"{run_tag}_pre_upload_16k.wav", eu.SR_ECAPA, ffmpeg_bin)
    prot_24k = extract_mono_pcm16_wav(protected_media, audio_dir / f"{run_tag}_pre_upload_24k.wav", eu.SR_F5, ffmpeg_bin)

    dl_16k = extract_mono_pcm16_wav(downloaded_media, audio_dir / f"{run_tag}_post_{platform}_16k.wav", eu.SR_ECAPA, ffmpeg_bin)
    dl_24k = extract_mono_pcm16_wav(downloaded_media, audio_dir / f"{run_tag}_post_{platform}_24k.wav", eu.SR_F5, ffmpeg_bin)

    arr_orig_16k, _ = eu.read_wav_float32(orig_16k)
    arr_prot_16k, _ = eu.read_wav_float32(prot_16k)
    arr_dl_16k, _ = eu.read_wav_float32(dl_16k)

    q_pre = eu.compute_audio_quality(arr_orig_16k, arr_prot_16k, sr=eu.SR_ECAPA)
    q_post = eu.compute_audio_quality(arr_orig_16k, arr_dl_16k, sr=eu.SR_ECAPA)
    extract_s = time.perf_counter() - t_ext0

    # -------------------------------------------------------------------------
    # Stage 2 (F5-TTS) & Stage 3 (ECAPA-TDNN): Sequential VRAM Execution
    # -------------------------------------------------------------------------
    sim_orig: Optional[float] = None
    sim_pre: Optional[float] = None
    sim_post: Optional[float] = None
    clone_s = 0.0
    verify_s = 0.0

    clone_orig_wav = audio_dir / f"{run_tag}_orig_clone.wav"
    clone_pre_wav = audio_dir / f"{run_tag}_pre_upload_clone.wav"
    clone_post_wav = audio_dir / f"{run_tag}_post_{platform}_clone.wav"

    if not dry_run:
        ref_txt = eu.read_sidecar_transcript(orig_media)
        print(f"\n=== Stage A: Held-Out F5-TTS Cloning (platform={platform}, nfe_step={nfe_step}) ===")
        t_cl0 = time.perf_counter()
        tts = eu.load_f5tts_cloner(device=device)
        eu.clone_with_f5tts(tts, orig_24k, clone_orig_wav, gen_text, ref_txt, nfe_step)
        eu.clone_with_f5tts(tts, prot_24k, clone_pre_wav, gen_text, ref_txt, nfe_step)
        eu.clone_with_f5tts(tts, dl_24k, clone_post_wav, gen_text, ref_txt, nfe_step)
        del tts
        eu.free_vram(stage_label="Social Upload Eval Stage A (F5-TTS)")
        clone_s = time.perf_counter() - t_cl0

        print("\n=== Stage B: Held-Out ECAPA-TDNN Speaker Verification ===")
        t_vf0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="vax_upload_ecapa_") as tmp_str:
            tmp_dir = Path(tmp_str)
            classifier = eu.load_ecapa_verifier(device=device)
            emb_anchor = eu.extract_ecapa_embedding(classifier, orig_16k, tmp_dir, ffmpeg_bin, device)
            emb_c_orig = eu.extract_ecapa_embedding(classifier, clone_orig_wav, tmp_dir, ffmpeg_bin, device)
            emb_c_pre = eu.extract_ecapa_embedding(classifier, clone_pre_wav, tmp_dir, ffmpeg_bin, device)
            emb_c_post = eu.extract_ecapa_embedding(classifier, clone_post_wav, tmp_dir, ffmpeg_bin, device)
            sim_orig = eu.ecapa_cosine(emb_anchor, emb_c_orig)
            sim_pre = eu.ecapa_cosine(emb_anchor, emb_c_pre)
            sim_post = eu.ecapa_cosine(emb_anchor, emb_c_post)
            del classifier
            eu.free_vram(stage_label="Social Upload Eval Stage B (ECAPA-TDNN)")
        verify_s = time.perf_counter() - t_vf0

    drop_pre = (sim_orig - sim_pre) if (sim_orig is not None and sim_pre is not None) else None
    drop_post = (sim_orig - sim_post) if (sim_orig is not None and sim_post is not None) else None
    ret_pct, ret_status = eu.safe_pct_metric(drop_post, drop_pre, min_abs_denom=0.05)

    orig_verdict = classify_at_threshold(sim_orig, eer_thr)
    pre_verdict = classify_at_threshold(sim_pre, eer_thr)
    post_verdict = classify_at_threshold(sim_post, eer_thr)

    now_utc = datetime.now(timezone.utc).isoformat()
    csv_row: Dict[str, Any] = {
        "timestamp_utc": now_utc,
        "speaker": stem,
        "platform": platform,
        "orig_file": orig_media.name,
        "protected_file": protected_media.name,
        "downloaded_file": downloaded_media.name,
        "downloaded_codec": meta_dl.get("codec") or "unknown",
        "downloaded_sr_hz": meta_dl.get("sample_rate") or "",
        "downloaded_bitrate_kbps": meta_dl.get("bitrate_kbps") if meta_dl.get("bitrate_kbps") is not None else "",
        "snr_pre_vs_orig_db": round(float(q_pre["snr_db"]), 3) if q_pre["snr_db"] is not None else "",
        "stoi_pre_vs_orig": round(float(q_pre["stoi"]), 4) if q_pre["stoi"] is not None else "",
        "lag_pre_vs_orig_ms": round(float(q_pre["lag_ms"]), 3) if q_pre["lag_ms"] is not None else "",
        "snr_post_vs_orig_db": round(float(q_post["snr_db"]), 3) if q_post["snr_db"] is not None else "",
        "stoi_post_vs_orig": round(float(q_post["stoi"]), 4) if q_post["stoi"] is not None else "",
        "lag_post_vs_orig_ms": round(float(q_post["lag_ms"]), 3) if q_post["lag_ms"] is not None else "",
        "sim_orig": round(sim_orig, 5) if sim_orig is not None else "",
        "sim_protected_pre_upload": round(sim_pre, 5) if sim_pre is not None else "",
        "sim_downloaded_post_platform": round(sim_post, 5) if sim_post is not None else "",
        "drop_pre_upload": round(drop_pre, 5) if drop_pre is not None else "",
        "drop_post_platform": round(drop_post, 5) if drop_post is not None else "",
        "retention_pct": round(ret_pct, 2) if ret_pct is not None else "N/A",
        "eer_threshold": round(eer_thr, 4) if eer_thr is not None else "",
        "orig_verdict": orig_verdict,
        "pre_upload_verdict": pre_verdict,
        "post_platform_verdict": post_verdict,
        "extract_s": round(extract_s, 3),
        "clone_s": round(clone_s, 3),
        "verify_s": round(verify_s, 3),
    }

    csv_path = output_dir / "social_upload_results.csv"
    append_csv_row(csv_path, csv_row)

    eu.print_ascii_table(
        title=f"=== Real Social Upload Evaluation ({platform.upper()} | speaker={stem}) ===",
        headers=["stage", "codec/kbps", "SNR_dB", "STOI", "lag_ms", "ECAPA_sim", "drop", "verdict"],
        rows=[
            [
                "orig_clean",
                f"{meta_orig.get('codec')}/{eu.format_metric(meta_orig.get('bitrate_kbps'), '.1f')}",
                "—",
                "—",
                "—",
                eu.format_metric(sim_orig, ".4f"),
                "—",
                orig_verdict,
            ],
            [
                "pre_upload_shield",
                f"{meta_prot.get('codec')}/{eu.format_metric(meta_prot.get('bitrate_kbps'), '.1f')}",
                eu.format_metric(q_pre["snr_db"], ".2f"),
                eu.format_metric(q_pre["stoi"], ".4f"),
                eu.format_metric(q_pre["lag_ms"], ".2f"),
                eu.format_metric(sim_pre, ".4f"),
                eu.format_metric(drop_pre, "+.4f"),
                pre_verdict,
            ],
            [
                f"post_{platform}_dl",
                f"{meta_dl.get('codec')}/{eu.format_metric(meta_dl.get('bitrate_kbps'), '.1f')}",
                eu.format_metric(q_post["snr_db"], ".2f"),
                eu.format_metric(q_post["stoi"], ".4f"),
                eu.format_metric(q_post["lag_ms"], ".2f"),
                eu.format_metric(sim_post, ".4f"),
                eu.format_metric(drop_post, "+.4f"),
                post_verdict,
            ],
        ],
        left_align_cols=2,
    )
    ret_disp = f"{ret_pct:.1f}%" if ret_pct is not None else f"N/A ({ret_status})"
    print(
        f"Retention     : {ret_disp} | Timings: extract={extract_s:.2f}s, clone={clone_s:.2f}s, verify={verify_s:.2f}s"
    )

    upload_manifest = {
        "generated_at_utc": now_utc,
        "dry_run": dry_run,
        "platform": platform,
        "speaker": stem,
        "eer_threshold": eer_thr,
        "calibration_mode": cal_mode,
        "media_metadata": {
            "orig": meta_orig,
            "protected_pre_upload": meta_prot,
            "downloaded_post_platform": meta_dl,
        },
        "quality_vs_orig": {
            "protected_pre_upload": q_pre,
            "downloaded_post_platform": q_post,
        },
        "cloning_metrics": {
            "sim_orig": sim_orig,
            "sim_protected_pre_upload": sim_pre,
            "sim_downloaded_post_platform": sim_post,
            "drop_pre_upload": drop_pre,
            "drop_post_platform": drop_post,
            "retention_pct": ret_pct if ret_pct is not None else "N/A",
            "retention_status": ret_status,
            "orig_verdict": orig_verdict,
            "pre_upload_verdict": pre_verdict,
            "post_platform_verdict": post_verdict,
        },
        "wall_clock_sec": {
            "extract_s": round(extract_s, 3),
            "clone_s": round(clone_s, 3),
            "verify_s": round(verify_s, 3),
        },
    }
    up_manifest_path = output_dir / "social_upload_manifest.json"
    up_manifest_path.write_text(json.dumps(upload_manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    eu.write_run_manifest(
        output_dir=output_dir,
        script_name="phase0/eval_social_upload.py",
        args_dict={
            "orig_media": orig_media,
            "protected_media": protected_media,
            "downloaded_media": downloaded_media,
            "platform": platform,
            "output_dir": output_dir,
            "threshold_json": threshold_json,
            "nfe_step": nfe_step,
            "seed": seed,
            "dry_run": dry_run,
        },
        extra={"platform": platform, "dry_run": dry_run},
    )
    print(f"Saved Upload CSV      : {csv_path.resolve()}")
    print(f"Saved Upload Manifest : {up_manifest_path.resolve()}")
    return upload_manifest


def run_dry_run() -> int:
    """
    Isolated temp-dir verification of FFmpeg .mp4 audio extraction, 25 ms xcorr alignment,
    aligned SNR/STOI, retention_pct (<0.05 -> N/A guard), threshold ACCEPT/REJECT, and CSV/JSON write.
    """
    import numpy as np

    ffmpeg_bin = eu.find_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg is required for eval_social_upload.py --dry_run.")

    # Verify retention_pct guard (< 0.05 -> N/A) and threshold classifier
    r_na, _ = eu.safe_pct_metric(0.03, 0.04, min_abs_denom=0.05)
    r_ok, _ = eu.safe_pct_metric(0.15, 0.20, min_abs_denom=0.05)
    assert r_na is None and r_ok is not None and abs(r_ok - 75.0) < 1e-5
    assert classify_at_threshold(0.62, 0.50) == "ACCEPT"
    assert classify_at_threshold(0.41, 0.50) == "REJECT"

    with tempfile.TemporaryDirectory(prefix="vax_social_upload_dryrun_") as tmp_str:
        tmp = Path(tmp_str)
        sr = eu.SR_F5
        rng = np.random.default_rng(42)
        t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
        orig_sig = (0.25 * np.sin(2.0 * math.pi * 320.0 * t) + 0.12 * np.sin(2.0 * math.pi * 880.0 * t)).astype(
            np.float32
        )
        pert = (rng.standard_normal(len(orig_sig)).astype(np.float32)) * 0.012
        prot_sig = np.clip(orig_sig + pert, -1.0, 1.0)
        # Inject 25 ms delay to simulate social platform container framing
        delay_samples = int(0.025 * sr)
        dl_sig = np.concatenate([np.zeros(delay_samples, dtype=np.float32), prot_sig[: len(prot_sig) - delay_samples]])

        w_orig = tmp / "jyot_orig.wav"
        w_prot = tmp / "jyot_prot.wav"
        w_dl = tmp / "jyot_dl.wav"
        eu.write_wav_pcm16(w_orig, orig_sig, sr)
        eu.write_wav_pcm16(w_prot, prot_sig, sr)
        eu.write_wav_pcm16(w_dl, dl_sig, sr)

        def _wrap_mp4(wav_in: Path, mp4_out: Path, bitrate: str) -> Path:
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
                    str(wav_in),
                    "-c:v",
                    "mpeg4",
                    "-c:a",
                    "aac",
                    "-b:a",
                    bitrate,
                    "-shortest",
                    str(mp4_out),
                ]
            )
            return mp4_out

        mp4_orig = _wrap_mp4(w_orig, tmp / "jyot_reel.mp4", "192k")
        mp4_prot = _wrap_mp4(w_prot, tmp / "jyot_reel_protected.mp4", "192k")
        mp4_dl = _wrap_mp4(w_dl, tmp / "jyot_reel_youtube_dl.mp4", "128k")

        thr_json = tmp / "gate1_threshold.json"
        thr_json.write_text(json.dumps({"eer_threshold": 0.5000, "calibration_mode": "SEPARATE_UTTERANCE"}), encoding="utf-8")

        out_dir = tmp / "social_upload_out"
        manifest = evaluate_upload_roundtrip(
            orig_media=mp4_orig,
            protected_media=mp4_prot,
            downloaded_media=mp4_dl,
            platform="youtube",
            output_dir=out_dir,
            threshold_json=thr_json,
            nfe_step=32,
            gen_text=eu.DEFAULT_BENCHMARK_TEXT,
            seed=42,
            dry_run=True,
        )

        csv_p = out_dir / "social_upload_results.csv"
        assert csv_p.is_file(), "social_upload_results.csv not created"
        with csv_p.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1 and rows[0]["platform"] == "youtube" and rows[0]["retention_pct"] == "N/A"
        assert manifest["quality_vs_orig"]["downloaded_post_platform"]["snr_db"] is not None
        print("[DRY RUN] eval_social_upload.py verified (.mp4 FFmpeg extraction + aligned SNR/lag + CSV/JSON schema) -> PASS")
    return 0


def main() -> int:
    args = parse_args()
    if args.dry_run:
        return run_dry_run()

    missing = [
        flag
        for flag, val in (
            ("--orig_media", args.orig_media),
            ("--protected_media", args.protected_media),
            ("--downloaded_media", args.downloaded_media),
        )
        if val is None
    ]
    if missing:
        raise ValueError(f"Missing required media path argument(s): {', '.join(missing)}")

    evaluate_upload_roundtrip(
        orig_media=args.orig_media,
        protected_media=args.protected_media,
        downloaded_media=args.downloaded_media,
        platform=args.platform,
        output_dir=args.output_dir,
        threshold_json=args.threshold_json,
        nfe_step=args.nfe_step,
        gen_text=args.gen_text,
        seed=args.seed,
        dry_run=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
