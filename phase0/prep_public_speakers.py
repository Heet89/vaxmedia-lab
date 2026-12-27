#!/usr/bin/env python3
"""
Phase 0 — Scale to N=10+ Multi-Utterance Public Speakers (`phase0/prep_public_speakers.py`).

Streams `openslr/librispeech_asr` (`validation.clean` / `test.clean`) with `streaming=True`
using ONLY packages already installed in `/content/vax_env` (`datasets`, `soundfile`, `scipy`,
`numpy` — ZERO new pip installs) so ~15 MB is fetched instead of multi-GB archives.

For each selected public speaker `i = 1..num_speakers` with `>= 2` distinct utterances in
`[min_sec, max_sec]`, writes 24 kHz mono 16-bit PCM WAVs:
  - `pub01_real.wav`, `pub01_ref.wav` ... `pub10_real.wav`, `pub10_ref.wav`
    (no extra underscores in the `pub01` speaker prefix, so `stem.split("_")[0]` works
    seamlessly with `gate1_calibrate.py` `SEPARATE_UTTERANCE (UNBIASED)` mode AND
    `social_shield_v2.py` / `social_shield_targeted.py`!).
  - Optional `--merge_from_dir` copies existing `<spk>_real.*` / `<spk>_ref.*` clips as 24 kHz
    mono PCM16 WAVs into `--output_dir` without modifying the source folder.
  - Writes `public_speakers_manifest.json` & `run_manifest.json`.
"""

from __future__ import annotations

import os

# Mandatory headless Matplotlib guard BEFORE any scientific/audio imports
os.environ["MPLBACKEND"] = "Agg"

import argparse
import io
import json
import math
import random
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_utils as eu  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream N=10+ multi-utterance public speakers (LibriSpeech clean) into 24 kHz PCM16 WAV pairs without new pip installs."
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data_public_n10"),
        help="Destination folder for pub01_real.wav, pub01_ref.wav, ..., and public_speakers_manifest.json (default: ./data_public_n10).",
    )
    parser.add_argument(
        "--num_speakers",
        type=int,
        default=10,
        help="Number of distinct multi-utterance public speakers to prepare (default: 10).",
    )
    parser.add_argument(
        "--min_sec",
        type=float,
        default=5.5,
        help="Minimum utterance duration in seconds (default: 5.5).",
    )
    parser.add_argument(
        "--max_sec",
        type=float,
        default=10.5,
        help="Maximum utterance duration in seconds (default: 10.5).",
    )
    parser.add_argument(
        "--merge_from_dir",
        type=Path,
        default=None,
        help="Optional local speaker folder (e.g. ./data): copies <spk>_real.* / <spk>_ref.* as 24 kHz WAVs without modifying source.",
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
        help="Verify streaming selection, 24 kHz resampling, pubXX_real/ref naming, --merge_from_dir, and gate1_calibrate discovery on CPU.",
    )
    return parser.parse_args()


def resample_to_24k_mono(audio_np, orig_sr: int) -> "np.ndarray":
    """Convert float waveform to mono 24 kHz float32 normalized gently if peak > 0.99."""
    import numpy as np
    from scipy.signal import resample_poly

    arr = np.asarray(audio_np, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    arr = arr.squeeze()
    if orig_sr != eu.SR_F5:
        g = math.gcd(int(orig_sr), int(eu.SR_F5))
        arr = resample_poly(arr, eu.SR_F5 // g, int(orig_sr) // g).astype(np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) > 0 else 0.0
    if peak > 0.98:
        arr = arr * (0.95 / peak)
    return np.clip(arr, -1.0, 1.0).astype(np.float32)


def decode_streaming_example_audio(example: Dict[str, Any]) -> Tuple["np.ndarray", int]:
    """
    Extract `(float32_1d_array, sample_rate)` from a HuggingFace `datasets` audio dict,
    supporting both decoded `{"array", "sampling_rate"}` and raw bytes `{"bytes", "path"}`.
    """
    import numpy as np

    aud = example.get("audio")
    if isinstance(aud, dict):
        if aud.get("array") is not None and aud.get("sampling_rate") is not None:
            return np.asarray(aud["array"], dtype=np.float32), int(aud["sampling_rate"])
        raw_bytes = aud.get("bytes")
        if raw_bytes is not None:
            import soundfile as sf

            data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            return np.asarray(data, dtype=np.float32), int(sr)
        aud_path = aud.get("path")
        if aud_path and Path(aud_path).is_file():
            import soundfile as sf

            data, sr = sf.read(str(aud_path), dtype="float32")
            return np.asarray(data, dtype=np.float32), int(sr)
    raise RuntimeError(f"Unable to decode audio payload from streaming dataset record (keys={list(example.keys())}).")


def iter_librispeech_clean_stream() -> Iterable[Tuple[str, Dict[str, Any]]]:
    """
    Stream `openslr/librispeech_asr` clean validation & test splits with `streaming=True`.
    Uses `Audio(decode=False)` + `soundfile` bytes decoding as an automatic fallback if
    `datasets`'s default audio decoder encounters `torchcodec` issues on Colab.
    """
    try:
        import datasets
    except ImportError as exc:
        raise RuntimeError(
            "`datasets` package is not installed in the active Python environment. "
            "Run inside `/content/vax_env/bin/python` (where `f5-tts==1.2.0` provides `datasets`)."
        ) from exc

    split_specs = [
        ("openslr/librispeech_asr", "clean", "validation"),
        ("openslr/librispeech_asr", "clean", "test"),
        ("openslr/librispeech_asr", None, "validation.clean"),
        ("openslr/librispeech_asr", None, "test.clean"),
    ]
    yielded_splits = 0

    for repo_id, cfg, split_name in split_specs:
        if yielded_splits >= 2 and cfg is None:
            break
        try:
            if cfg is not None:
                ds = datasets.load_dataset(repo_id, cfg, split=split_name, streaming=True)
            else:
                ds = datasets.load_dataset(repo_id, split=split_name, streaming=True)
        except Exception:
            continue

        # Prefer raw-bytes Audio(decode=False) + soundfile when available to avoid torchcodec crashes
        try:
            ds_raw = ds.cast_column("audio", datasets.Audio(decode=False))
            for ex in ds_raw:
                yield f"{repo_id}:{cfg or 'default'}:{split_name}", ex
            yielded_splits += 1
            continue
        except Exception:
            pass

        for ex in ds:
            yield f"{repo_id}:{cfg or 'default'}:{split_name}", ex
        yielded_splits += 1

    if yielded_splits == 0:
        raise RuntimeError("Failed to open `openslr/librispeech_asr` validation/test clean splits via streaming=True.")


def collect_speaker_pairs_from_stream(
    stream_iter: Iterable[Tuple[str, Dict[str, Any]]],
    num_speakers: int,
    min_sec: float,
    max_sec: float,
    seed: int,
) -> List[Dict[str, Any]]:
    """
    Collect `num_speakers` distinct speakers, each having 2 distinct utterances in `[min_sec, max_sec]`.
    Uses a small deterministic candidate pool seeded by `seed` while keeping network streaming bounded.
    """
    if num_speakers < 1:
        raise ValueError("--num_speakers must be >= 1.")
    if min_sec <= 0.5 or max_sec <= min_sec:
        raise ValueError(f"Invalid duration window [{min_sec}, {max_sec}] seconds.")

    # Gather slightly more speakers (up to num_speakers + 4) so `--seed` deterministically selects/orders
    target_pool = num_speakers + 4
    by_speaker: Dict[str, List[Dict[str, Any]]] = {}
    seen_utt_ids: set[str] = set()
    completed_speakers: List[str] = []

    for split_label, ex in stream_iter:
        raw_spk = ex.get("speaker_id")
        if raw_spk is None:
            continue
        spk_key = str(raw_spk).strip()
        if not spk_key:
            continue
        if len(by_speaker.get(spk_key, [])) >= 2:
            continue

        utt_id = str(ex.get("id") or f"{spk_key}_{len(seen_utt_ids)}")
        if utt_id in seen_utt_ids:
            continue

        arr, sr = decode_streaming_example_audio(ex)
        if sr <= 0 or len(arr) == 0:
            continue
        dur_sec = float(len(arr)) / float(sr)
        if dur_sec < min_sec or dur_sec > max_sec:
            continue

        seen_utt_ids.add(utt_id)
        wav_24k = resample_to_24k_mono(arr, orig_sr=sr)
        transcript = str(ex.get("text") or "").strip()

        clips = by_speaker.setdefault(spk_key, [])
        clips.append(
            {
                "utt_id": utt_id,
                "split": split_label,
                "duration_sec": round(float(len(wav_24k)) / float(eu.SR_F5), 3),
                "orig_sr": sr,
                "transcript": transcript,
                "wav_24k": wav_24k,
            }
        )
        if len(clips) == 2:
            completed_speakers.append(spk_key)
            if len(completed_speakers) >= target_pool:
                break

    if len(completed_speakers) < num_speakers:
        raise RuntimeError(
            f"Only discovered {len(completed_speakers)} multi-utterance speakers within "
            f"[{min_sec:.1f}s, {max_sec:.1f}s] (requested --num_speakers {num_speakers}). "
            "Widen --min_sec / --max_sec and retry."
        )

    rng = random.Random(seed)
    chosen_keys = list(completed_speakers)
    if len(chosen_keys) > num_speakers:
        rng.shuffle(chosen_keys)
        chosen_keys = sorted(chosen_keys[:num_speakers], key=lambda k: completed_speakers.index(k))

    selected: List[Dict[str, Any]] = []
    for idx, spk_key in enumerate(chosen_keys, start=1):
        prefix = f"pub{idx:02d}"  # No underscores inside prefix -> stem.split("_")[0] == "pub01"
        pair = by_speaker[spk_key][:2]
        selected.append(
            {
                "vax_speaker_id": prefix,
                "source_speaker_id": spk_key,
                "real_clip": pair[0],
                "ref_clip": pair[1],
            }
        )
    return selected


def merge_existing_speakers(
    merge_from_dir: Path,
    output_dir: Path,
    ffmpeg_bin: Optional[str],
) -> List[Dict[str, Any]]:
    """
    Non-destructively copy `<spk>_real.*` and `<spk>_ref.*` clips from `merge_from_dir` into
    `output_dir` as 24 kHz mono PCM16 WAVs without modifying `merge_from_dir`.
    """
    if not merge_from_dir.exists() or not merge_from_dir.is_dir():
        raise FileNotFoundError(f"--merge_from_dir not found: {merge_from_dir.resolve()}")

    skip_markers = ("_shielded", "_noise_ctrl", "_protected", "_clone", "_cloned", "_indic_cloned", "_orig")
    merged: List[Dict[str, Any]] = []

    for src in sorted(merge_from_dir.iterdir()):
        if not src.is_file() or src.suffix.lower() not in eu.AUDIO_EXTENSIONS:
            continue
        low_stem = src.stem.lower()
        if any(m in low_stem for m in skip_markers):
            continue
        if not (low_stem.endswith("_real") or low_stem.endswith("_ref")):
            continue

        parts = low_stem.split("_")
        spk_prefix = parts[0]
        role = "real" if low_stem.endswith("_real") else "ref"
        dst_wav = output_dir / f"{spk_prefix}_{role}.wav"
        eu.convert_to_wav(src, dst_wav, sample_rate=eu.SR_F5, ffmpeg_bin=ffmpeg_bin)
        arr, _ = eu.read_wav_float32(dst_wav)
        dur_s = round(float(len(arr)) / float(eu.SR_F5), 3)

        sidecar_txt = eu.read_sidecar_transcript(src)
        if sidecar_txt:
            dst_wav.with_suffix(".txt").write_text(sidecar_txt + "\n", encoding="utf-8", newline="\n")

        merged.append(
            {
                "vax_speaker_id": spk_prefix,
                "role": role,
                "source_file": str(src),
                "output_wav": dst_wav.name,
                "duration_sec": dur_s,
                "sample_rate": eu.SR_F5,
            }
        )
    return merged


def write_prepared_dataset(
    selected: List[Dict[str, Any]],
    output_dir: Path,
    merge_from_dir: Optional[Path],
    args_dict: Dict[str, Any],
    ffmpeg_bin: Optional[str],
    dry_run: bool = False,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    public_entries: List[Dict[str, Any]] = []

    for item in selected:
        prefix = item["vax_speaker_id"]
        assert "_" not in prefix, f"Speaker prefix must not contain underscores: {prefix}"

        for role, clip_key in (("real", "real_clip"), ("ref", "ref_clip")):
            clip = item[clip_key]
            wav_name = f"{prefix}_{role}.wav"
            wav_path = output_dir / wav_name
            eu.write_wav_pcm16(wav_path, clip["wav_24k"], eu.SR_F5)
            if clip.get("transcript"):
                wav_path.with_suffix(".txt").write_text(str(clip["transcript"]) + "\n", encoding="utf-8", newline="\n")

        public_entries.append(
            {
                "vax_speaker_id": prefix,
                "source_dataset": "openslr/librispeech_asr",
                "source_speaker_id": item["source_speaker_id"],
                "real_wav": f"{prefix}_real.wav",
                "real_utt_id": item["real_clip"]["utt_id"],
                "real_duration_sec": item["real_clip"]["duration_sec"],
                "ref_wav": f"{prefix}_ref.wav",
                "ref_utt_id": item["ref_clip"]["utt_id"],
                "ref_duration_sec": item["ref_clip"]["duration_sec"],
                "sample_rate": eu.SR_F5,
            }
        )

    merged_entries: List[Dict[str, Any]] = []
    if merge_from_dir is not None:
        merged_entries = merge_existing_speakers(
            merge_from_dir=merge_from_dir,
            output_dir=output_dir,
            ffmpeg_bin=ffmpeg_bin,
        )

    all_spk_ids = sorted(
        {e["vax_speaker_id"] for e in public_entries} | {m["vax_speaker_id"] for m in merged_entries}
    )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "output_dir": str(output_dir),
        "sample_rate_hz": eu.SR_F5,
        "num_public_speakers": len(public_entries),
        "total_distinct_speakers": len(all_spk_ids),
        "speaker_ids": all_spk_ids,
        "public_speakers": public_entries,
        "merged_local_clips": merged_entries,
        "ready_cli_commands": {
            "gate1_unbiased_eer": f"python phase0/gate1_calibrate.py --input_dir {output_dir.as_posix()} --output_dir outputs/gate1_n10",
            "social_shield_targeted": f"python phase0/social_shield_targeted.py --input_dir {output_dir.as_posix()} --eval_platforms --output_dir outputs/social_targeted_n10",
        },
    }
    manifest_path = output_dir / "public_speakers_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    eu.write_run_manifest(
        output_dir=output_dir,
        script_name="phase0/prep_public_speakers.py",
        args_dict=args_dict,
        extra={
            "num_public_speakers": len(public_entries),
            "num_merged_clips": len(merged_entries),
            "total_distinct_speakers": len(all_spk_ids),
            "dry_run": dry_run,
        },
    )
    print(
        f"[prep_public_speakers] Wrote {len(public_entries)} public speaker pair(s) "
        f"({2 * len(public_entries)} WAVs @ 24 kHz) + {len(merged_entries)} merged clip(s) -> {output_dir.resolve()}"
    )
    print(f"Saved Speaker Manifest : {manifest_path.resolve()}")
    return manifest


def run_dry_run() -> int:
    """
    Offline CPU dry-run verifying:
      1. Streaming duration filter (`[5.5s, 10.5s]`), 16k -> 24k resampling, and 10-speaker pairing.
      2. Exact `pub01_real.wav`..`pub10_ref.wav` naming (`stem.split('_')[0]` has zero extra underscores).
      3. Non-destructive `--merge_from_dir` copying without altering source files.
      4. Direct compatibility with `gate1_calibrate.discover_speaker_clips` (>=10 multi-clip speakers -> UNBIASED).
    """
    import numpy as np
    import gate1_calibrate as g1

    ffmpeg_bin = eu.find_ffmpeg()

    with tempfile.TemporaryDirectory(prefix="vax_prep_pub_dryrun_") as tmp_str:
        tmp = Path(tmp_str)
        src_merge = tmp / "user_data"
        out_dir = tmp / "data_public_n10"
        src_merge.mkdir(parents=True)

        # Create 1 local user speaker clip (`jyot_real.wav`) to verify non-destructive --merge_from_dir
        t_u = np.linspace(0.0, 6.0, 6 * eu.SR_ECAPA, endpoint=False, dtype=np.float32)
        eu.write_wav_pcm16(src_merge / "jyot_real.wav", 0.2 * np.sin(2.0 * math.pi * 310.0 * t_u), eu.SR_ECAPA)
        orig_mtime = os.path.getmtime(src_merge / "jyot_real.wav")

        # Synthesize deterministic 12-speaker streaming fixture (including too-short 3.0s clips that must be filtered out)
        def _synthetic_stream() -> Iterable[Tuple[str, Dict[str, Any]]]:
            sr_in = 16000
            for spk_idx in range(1, 13):
                spk_id = f"LS{1000 + spk_idx}"
                # Short 3.0s clip -> MUST be skipped by [5.5, 10.5] filter
                short_arr = np.zeros(3 * sr_in, dtype=np.float32)
                yield "synthetic:clean:validation", {
                    "speaker_id": spk_id,
                    "id": f"{spk_id}_short",
                    "text": "TOO SHORT",
                    "audio": {"array": short_arr, "sampling_rate": sr_in},
                }
                for u_idx, dur in enumerate((6.2, 7.4), start=1):
                    n_samp = int(round(dur * sr_in))
                    t = np.linspace(0.0, dur, n_samp, endpoint=False, dtype=np.float32)
                    sig = 0.22 * np.sin(2.0 * math.pi * (180.0 + 15.0 * spk_idx + 20.0 * u_idx) * t)
                    yield "synthetic:clean:validation", {
                        "speaker_id": spk_id,
                        "id": f"{spk_id}_utt{u_idx}",
                        "text": f"Synthetic clean validation utterance {u_idx} for speaker {spk_id}.",
                        "audio": {"array": sig, "sampling_rate": sr_in},
                    }

        selected = collect_speaker_pairs_from_stream(
            stream_iter=_synthetic_stream(),
            num_speakers=10,
            min_sec=5.5,
            max_sec=10.5,
            seed=42,
        )
        assert len(selected) == 10

        manifest = write_prepared_dataset(
            selected=selected,
            output_dir=out_dir,
            merge_from_dir=src_merge,
            args_dict={
                "output_dir": out_dir,
                "num_speakers": 10,
                "min_sec": 5.5,
                "max_sec": 10.5,
                "merge_from_dir": src_merge,
                "seed": 42,
                "dry_run": True,
            },
            ffmpeg_bin=ffmpeg_bin,
            dry_run=True,
        )

        # Verify source merge dir untouched & all 20 public WAVs + 1 merged WAV exist at 24 kHz
        assert os.path.getmtime(src_merge / "jyot_real.wav") == orig_mtime
        assert (out_dir / "pub01_real.wav").is_file() and (out_dir / "pub10_ref.wav").is_file()
        assert (out_dir / "jyot_real.wav").is_file()
        arr_chk, sr_chk = eu.read_wav_float32(out_dir / "pub01_real.wav")
        assert sr_chk == eu.SR_F5 and len(arr_chk) > 5 * eu.SR_F5

        # Verify seamless discovery by gate1_calibrate.py (10 multi-clip speakers -> UNBIASED mode!)
        grouped = g1.discover_speaker_clips(out_dir)
        multi = {k: v for k, v in grouped.items() if len(v) >= 2}
        assert len(multi) == 10 and "pub01" in multi and "pub10" in multi
        assert manifest["num_public_speakers"] == 10 and manifest["total_distinct_speakers"] == 11

        print(
            "[DRY RUN] prep_public_speakers.py verified (10 speaker pairs @ 24 kHz, "
            "pub01..pub10 gate1_calibrate UNBIASED compatibility, non-destructive --merge_from_dir) -> PASS"
        )
    return 0


def main() -> int:
    args = parse_args()
    eu.apply_compat_shims()
    eu.seed_everything(args.seed)

    if args.dry_run:
        return run_dry_run()

    ffmpeg_bin = eu.find_ffmpeg()
    print(
        f"=== VaxMedia Public Multi-Utterance Speaker Prep (N={args.num_speakers}, "
        f"window=[{args.min_sec:.1f}s, {args.max_sec:.1f}s]) ==="
    )
    selected = collect_speaker_pairs_from_stream(
        stream_iter=iter_librispeech_clean_stream(),
        num_speakers=args.num_speakers,
        min_sec=args.min_sec,
        max_sec=args.max_sec,
        seed=args.seed,
    )
    write_prepared_dataset(
        selected=selected,
        output_dir=args.output_dir,
        merge_from_dir=args.merge_from_dir,
        args_dict=vars(args),
        ffmpeg_bin=ffmpeg_bin,
        dry_run=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
