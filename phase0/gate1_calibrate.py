#!/usr/bin/env python3
"""
Phase 0 — Gate 1 Utility: Bias-Aware ECAPA-TDNN EER Threshold Calibration.

Produces a reproducible calibrated threshold JSON (`gate1_threshold.json`) and pairwise
score audit (`gate1_pairs.csv`) for `phase0/gate3_whatsapp_eval.py --threshold <val>`.

Calibration Modes:
  1. SEPARATE_UTTERANCE (UNBIASED) [Preferred]:
     Uses distinct recordings per speaker (e.g. `<speaker>_ref.*` + `<speaker>_real.*`).
  2. SPLIT_SAME_CLIP_BIASED [Fallback ONLY when --allow_single_clip_split is passed]:
     Splits single clips into two non-overlapping halves (with a 0.5 s center gap when
     duration >= 5.0 s) and emits a loud acoustic-leakage bias warning.

Requires at least 3 valid speakers (fails loudly otherwise; never fabricates thresholds).
"""

from __future__ import annotations

import os

# Mandatory headless Matplotlib guard BEFORE any scientific/audio imports
os.environ["MPLBACKEND"] = "Agg"

import argparse
import csv
import datetime
import itertools
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_utils as eu  # noqa: E402

MODE_UNBIASED = "SEPARATE_UTTERANCE (UNBIASED)"
MODE_BIASED_SPLIT = "SPLIT_SAME_CLIP_BIASED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 0 Gate 1: Bias-aware ECAPA-TDNN EER threshold calibration."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("data"),
        help="Directory with clean speaker audio clips (prefer <speaker>_ref.* + <speaker>_real.* pairs).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs") / "gate1",
        help="Directory to write gate1_pairs.csv, gate1_threshold.json, and run_manifest.json.",
    )
    parser.add_argument(
        "--allow_single_clip_split",
        action="store_true",
        help="Fallback when speakers only have 1 clip: split single clips (marks SPLIT_SAME_CLIP_BIASED).",
    )
    parser.add_argument(
        "--cloner_dir",
        type=Path,
        default=None,
        help="Optional folder of Gate 1 cloned WAVs (<speaker>_*clone*.wav) to score Attack Success Rate %%.",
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
        help="Run CPU verification of discovery, bias warnings, pure-NumPy ROC-AUC/EER math, and JSON schema.",
    )
    return parser.parse_args()


def discover_speaker_clips(input_dir: Path) -> Dict[str, List[Path]]:
    """Discover clean speaker clips grouped by normalized speaker prefix (<speaker>_*)."""
    if not input_dir.exists():
        raise FileNotFoundError(f"--input_dir does not exist: {input_dir.resolve()}")

    skip_tokens = (
        "_shielded",
        "_noise_ctrl",
        "_clone",
        "_cloned",
        "_indic_cloned",
        "_unpurified",
        "_ffmpeg_afftdn",
        "_noisereduce",
        "_metricgan_plus",
    )
    grouped: Dict[str, List[Path]] = {}
    for p in sorted(input_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in eu.AUDIO_EXTENSIONS:
            continue
        low = p.stem.lower()
        if any(tok in low for tok in skip_tokens):
            continue
        spk = low.split("_")[0]
        grouped.setdefault(spk, []).append(p)

    # Sort each speaker's clips so *_ref comes before *_real deterministically
    for spk, files in grouped.items():
        files.sort(key=lambda x: (0 if x.stem.lower().endswith("_ref") else 1, x.name.lower()))
    return grouped


def discover_cloner_files(cloner_dir: Path, known_speakers: List[str]) -> Dict[str, List[Path]]:
    """Discover optional zero-shot cloned audio files grouped by speaker ID."""
    if not cloner_dir.exists():
        raise FileNotFoundError(f"--cloner_dir does not exist: {cloner_dir.resolve()}")

    by_spk: Dict[str, List[Path]] = {}
    sorted_spks = sorted(known_speakers, key=len, reverse=True)
    for p in sorted(cloner_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in eu.AUDIO_EXTENSIONS:
            continue
        low = p.stem.lower()
        matched: Optional[str] = None
        for spk in sorted_spks:
            if low == spk or low.startswith(f"{spk}_") or low.startswith(f"{spk}-"):
                matched = spk
                break
        if matched is not None:
            by_spk.setdefault(matched, []).append(p)
    return by_spk


def prepare_calibration_segments(
    grouped: Dict[str, List[Path]],
    allow_single_clip_split: bool,
    tmp_dir: Path,
    ffmpeg_bin: Optional[str],
) -> Tuple[str, Dict[str, List[Tuple[str, Path]]], Optional[str]]:
    """
    Prepare 16 kHz mono WAV segments per speaker.
    Returns (calibration_mode, speaker_segments, bias_warning).
    """
    multi_clip_speakers = {spk: paths for spk, paths in grouped.items() if len(paths) >= 2}
    single_clip_speakers = {spk: paths for spk, paths in grouped.items() if len(paths) == 1}

    if len(multi_clip_speakers) >= 3:
        mode = MODE_UNBIASED
        bias_warning: Optional[str] = None
        if single_clip_speakers:
            print(
                f"[Gate 1] Using {len(multi_clip_speakers)} multi-utterance speakers in UNBIASED mode "
                f"(skipping {len(single_clip_speakers)} single-clip speaker(s): {sorted(single_clip_speakers)})."
            )
        segments: Dict[str, List[Tuple[str, Path]]] = {}
        for spk, paths in sorted(multi_clip_speakers.items()):
            seg_list: List[Tuple[str, Path]] = []
            for idx, p in enumerate(paths):
                w16 = eu.convert_to_wav(p, tmp_dir / f"{spk}_utt{idx}_{p.stem}_16k.wav", eu.SR_ECAPA, ffmpeg_bin)
                seg_list.append((p.name, w16))
            segments[spk] = seg_list
        return mode, segments, bias_warning

    total_available = len(grouped)
    if total_available < 3:
        raise RuntimeError(
            f"Gate 1 calibration requires at least 3 distinct speakers, but found only {total_available} "
            f"({sorted(grouped.keys())}) in --input_dir. Refusing to emit an under-determined threshold."
        )

    if not allow_single_clip_split:
        raise RuntimeError(
            f"Found {total_available} speakers ({sorted(grouped.keys())}), but fewer than 3 have separate "
            "`<speaker>_ref.*` + `<speaker>_real.*` utterance pairs. Add a second recording per speaker for "
            "unbiased EER calibration, or pass `--allow_single_clip_split` to enable biased split-clip fallback."
        )

    bias_warning = (
        "WARNING [SPLIT_SAME_CLIP_BIASED]: Single recordings were split into halves. Shared room acoustics, "
        "microphone coloration, and background noise floor inflate genuine same-speaker cosine similarity "
        "and bias the EER threshold upward. Collect separate utterances (<speaker>_ref + <speaker>_real) "
        "before making production false-acceptance claims."
    )
    print("\n" + "!" * 78)
    print(bias_warning)
    print("!" * 78 + "\n")

    segments = {}
    for spk, paths in sorted(grouped.items()):
        if len(paths) >= 2:
            seg_list = []
            for idx, p in enumerate(paths):
                w16 = eu.convert_to_wav(p, tmp_dir / f"{spk}_utt{idx}_{p.stem}_16k.wav", eu.SR_ECAPA, ffmpeg_bin)
                seg_list.append((p.name, w16))
            segments[spk] = seg_list
        else:
            src = paths[0]
            w16 = eu.convert_to_wav(src, tmp_dir / f"{spk}_full_16k.wav", eu.SR_ECAPA, ffmpeg_bin)
            arr, sr = eu.read_wav_float32(w16)
            dur_sec = len(arr) / float(sr)
            if dur_sec < 1.5:
                raise RuntimeError(
                    f"Clip '{src.name}' for speaker '{spk}' is too short ({dur_sec:.2f}s < 1.50s) to split."
                )
            mid = len(arr) // 2
            if dur_sec >= 5.0:
                half_gap = int(round(0.25 * sr))  # 0.50 s total center gap
                part_a = arr[: mid - half_gap]
                part_b = arr[mid + half_gap :]
                gap_tag = "gap0.5s"
            else:
                part_a = arr[:mid]
                part_b = arr[mid:]
                gap_tag = "nogap_short"

            wav_a = tmp_dir / f"{spk}_half1_16k.wav"
            wav_b = tmp_dir / f"{spk}_half2_16k.wav"
            eu.write_wav_pcm16(wav_a, part_a, sr)
            eu.write_wav_pcm16(wav_b, part_b, sr)
            segments[spk] = [
                (f"{src.name}[half1_{gap_tag}]", wav_a),
                (f"{src.name}[half2_{gap_tag}]", wav_b),
            ]

    if len(segments) < 3:
        raise RuntimeError(f"Fewer than 3 valid speakers remained after audio preparation ({len(segments)}).")

    return MODE_BIASED_SPLIT, segments, bias_warning


def compute_eer_and_auc(
    same_scores: List[float],
    diff_scores: List[float],
) -> Dict[str, float]:
    """
    Compute EER threshold (0.10 to 0.95 sweep with midpoint tie-breaking), EER %,
    FAR %, FRR %, trapezoidal ROC-AUC (pure NumPy, zero sklearn), and separation gap.
    """
    import numpy as np

    if not same_scores or not diff_scores:
        raise ValueError("Both same_scores and diff_scores must be non-empty for EER/AUC computation.")

    pos = np.asarray(same_scores, dtype=np.float64)
    neg = np.asarray(diff_scores, dtype=np.float64)

    grid = np.linspace(0.10, 0.95, 8501, dtype=np.float64)
    # Vectorized FAR / FRR across threshold grid: [G, 1] vs [1, M]
    far_vec = np.mean(neg[None, :] >= grid[:, None], axis=1) * 100.0
    frr_vec = np.mean(pos[None, :] < grid[:, None], axis=1) * 100.0
    abs_diff = np.abs(far_vec - frr_vec)

    min_diff = float(np.min(abs_diff))
    # Midpoint tie-breaking avoids pinning threshold to the left edge when separation is 100%
    best_indices = np.where(np.isclose(abs_diff, min_diff, atol=1e-9))[0]
    chosen_idx = int(best_indices[len(best_indices) // 2])

    eer_thr = float(grid[chosen_idx])
    far_at_eer = float(far_vec[chosen_idx])
    frr_at_eer = float(frr_vec[chosen_idx])
    eer_pct = 0.5 * (far_at_eer + frr_at_eer)

    # Full-range ROC curve from threshold=+1.01 (FPR=0, TPR=0) down to -1.01 (FPR=1, TPR=1)
    unique_scores = np.unique(np.concatenate([pos, neg]))
    roc_thrs = np.concatenate([[1.01], unique_scores[::-1], [-1.01]])
    tpr = np.mean(pos[None, :] >= roc_thrs[:, None], axis=1)
    fpr = np.mean(neg[None, :] >= roc_thrs[:, None], axis=1)

    # Sort monotonically by FPR then TPR and integrate via version-agnostic trapezoidal rule
    order = np.lexsort((tpr, fpr))
    fpr_sorted = fpr[order]
    tpr_sorted = tpr[order]
    roc_auc = float(
        np.clip(np.sum(0.5 * (tpr_sorted[1:] + tpr_sorted[:-1]) * np.diff(fpr_sorted)), 0.0, 1.0)
    )

    mean_same = float(np.mean(pos))
    mean_diff = float(np.mean(neg))
    return {
        "eer_threshold": round(eer_thr, 4),
        "eer_pct": round(eer_pct, 3),
        "far_at_eer_pct": round(far_at_eer, 3),
        "frr_at_eer_pct": round(frr_at_eer, 3),
        "roc_auc": round(roc_auc, 5),
        "mean_same_sim": round(mean_same, 5),
        "mean_diff_sim": round(mean_diff, 5),
        "separation_gap": round(mean_same - mean_diff, 5),
    }


def run_dry_run_math_self_tests() -> None:
    """Verify pure-NumPy EER sweep and trapezoidal ROC-AUC on known distributions."""
    # Test 1: Perfect separation -> AUC = 1.0, EER = 0.0%, midpoint threshold ~ 0.525
    res_perfect = compute_eer_and_auc([0.80, 0.85, 0.90], [0.15, 0.20, 0.25])
    if abs(res_perfect["roc_auc"] - 1.0) > 1e-6 or res_perfect["eer_pct"] != 0.0:
        raise AssertionError(f"Perfect-separation ROC-AUC test failed: {res_perfect}")
    if not (0.48 <= res_perfect["eer_threshold"] <= 0.57):
        raise AssertionError(f"Midpoint EER tie-breaking test failed: {res_perfect}")

    # Test 2: Identical distributions -> AUC ~ 0.5
    res_overlap = compute_eer_and_auc([0.30, 0.50, 0.70, 0.90], [0.30, 0.50, 0.70, 0.90])
    if not (0.45 <= res_overlap["roc_auc"] <= 0.55):
        raise AssertionError(f"Chance-level ROC-AUC test failed: {res_overlap}")

    print(
        f"[DRY RUN] ROC-AUC & EER math self-tests passed "
        f"(perfect AUC={res_perfect['roc_auc']:.4f}, midpoint thr={res_perfect['eer_threshold']:.4f})."
    )


def main() -> int:
    args = parse_args()
    eu.apply_compat_shims()
    eu.seed_everything(args.seed)

    import torch

    device = "cuda" if (torch.cuda.is_available() and not args.dry_run) else "cpu"
    ffmpeg_bin = eu.find_ffmpeg()

    print("=== Phase 0 Gate 1: ECAPA-TDNN EER Threshold Calibration ===")
    print(f"Device       : {device} | Dry-run: {args.dry_run} | Seed: {args.seed}")

    if args.dry_run:
        run_dry_run_math_self_tests()

    grouped = discover_speaker_clips(args.input_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="vax_gate1_cal_") as tmp_str:
        tmp_dir = Path(tmp_str)
        cal_mode, segments, bias_warning = prepare_calibration_segments(
            grouped=grouped,
            allow_single_clip_split=args.allow_single_clip_split,
            tmp_dir=tmp_dir,
            ffmpeg_bin=ffmpeg_bin,
        )

        num_speakers = len(segments)
        prelim_warning: Optional[str] = None
        if num_speakers < 10:
            prelim_warning = "PRELIMINARY (N<10 speakers) — expand dataset before final hackathon claims."
            print(f"WARNING      : {prelim_warning}")

        print(f"Mode         : {cal_mode} | Speakers (N={num_speakers}): {', '.join(sorted(segments))}")

        if args.dry_run:
            # Emit dry-run schema verification files with null thresholds (zero fabricated ECAPA scores)
            dry_payload: Dict[str, Any] = {
                "status": "DRY_RUN_NO_MODEL_SCORES",
                "eer_threshold": None,
                "eer_pct": None,
                "far_at_eer_pct": None,
                "frr_at_eer_pct": None,
                "roc_auc": None,
                "separation_gap": None,
                "num_speakers": num_speakers,
                "speakers": sorted(segments.keys()),
                "calibration_mode": cal_mode,
                "bias_warning": bias_warning,
                "preliminary_warning": prelim_warning,
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "cli_threshold_snippet": "--threshold <RUN_WITHOUT_DRY_RUN_ON_COLAB>",
            }
            thr_json = args.output_dir / "gate1_threshold.json"
            thr_json.write_text(json.dumps(dry_payload, indent=2) + "\n", encoding="utf-8")
            manifest_out = eu.write_run_manifest(
                output_dir=args.output_dir,
                script_name="phase0/gate1_calibrate.py",
                args_dict=vars(args),
                extra={"calibration_mode": cal_mode, "num_speakers": num_speakers, "dry_run": True},
            )
            print(f"[DRY RUN] Verified discovery & wrote schema preview: {thr_json.resolve()}")
            print(f"[DRY RUN] Saved Run Manifest: {manifest_out.resolve()}")
            print("[DRY RUN] Gate 1 calibration verification -> PASS")
            return 0

        # Load held-out ECAPA-TDNN verifier and embed all prepared segments
        classifier = eu.load_ecapa_verifier(device=device)
        seg_embeddings: Dict[str, List[Tuple[str, Any]]] = {}
        for spk, seg_list in sorted(segments.items()):
            emb_items: List[Tuple[str, Any]] = []
            for label, wav16_p in seg_list:
                emb = eu.extract_ecapa_embedding(classifier, wav16_p, tmp_dir, ffmpeg_bin, device)
                emb_items.append((label, emb))
            seg_embeddings[spk] = emb_items

        pair_rows: List[Dict[str, Any]] = []
        same_scores: List[float] = []
        diff_scores: List[float] = []

        # 1. Genuine same-speaker pairs
        for spk, emb_items in sorted(seg_embeddings.items()):
            for (lbl_a, emb_a), (lbl_b, emb_b) in itertools.combinations(emb_items, 2):
                sim = eu.ecapa_cosine(emb_a, emb_b)
                same_scores.append(sim)
                pair_rows.append(
                    {
                        "pair_type": "genuine",
                        "speaker_a": spk,
                        "file_a": lbl_a,
                        "speaker_b": spk,
                        "file_b": lbl_b,
                        "cosine_similarity": round(sim, 5),
                        "calibration_mode": cal_mode,
                    }
                )

        # 2. Impostor cross-speaker pairs (use primary anchor utterance [0] per speaker + all cross pairs)
        spk_names = sorted(seg_embeddings.keys())
        for spk_a, spk_b in itertools.combinations(spk_names, 2):
            for lbl_a, emb_a in seg_embeddings[spk_a]:
                for lbl_b, emb_b in seg_embeddings[spk_b]:
                    sim = eu.ecapa_cosine(emb_a, emb_b)
                    diff_scores.append(sim)
                    pair_rows.append(
                        {
                            "pair_type": "impostor",
                            "speaker_a": spk_a,
                            "file_a": lbl_a,
                            "speaker_b": spk_b,
                            "file_b": lbl_b,
                            "cosine_similarity": round(sim, 5),
                            "calibration_mode": cal_mode,
                        }
                    )

        metrics = compute_eer_and_auc(same_scores=same_scores, diff_scores=diff_scores)
        eer_thr = metrics["eer_threshold"]

        # Optional: evaluate baseline cloner Attack Success Rate % at calibrated EER threshold
        cloner_summary: Optional[Dict[str, Any]] = None
        if args.cloner_dir is not None:
            clone_files = discover_cloner_files(args.cloner_dir, spk_names)
            clone_sims: List[float] = []
            for spk, c_paths in sorted(clone_files.items()):
                anchor_lbl, anchor_emb = seg_embeddings[spk][0]
                for cp in c_paths:
                    c_emb = eu.extract_ecapa_embedding(classifier, cp, tmp_dir, ffmpeg_bin, device)
                    csim = eu.ecapa_cosine(anchor_emb, c_emb)
                    clone_sims.append(csim)
                    pair_rows.append(
                        {
                            "pair_type": "clone_vs_target",
                            "speaker_a": spk,
                            "file_a": anchor_lbl,
                            "speaker_b": spk,
                            "file_b": cp.name,
                            "cosine_similarity": round(csim, 5),
                            "calibration_mode": cal_mode,
                        }
                    )
            if clone_sims:
                hits = sum(1 for s in clone_sims if s >= eer_thr)
                cloner_summary = {
                    "num_clones_scored": len(clone_sims),
                    "mean_clone_sim": round(sum(clone_sims) / len(clone_sims), 5),
                    "attack_success_rate_pct": round((100.0 * hits) / len(clone_sims), 2),
                }

        del classifier
        eu.free_vram(stage_label="Gate 1 Calibration (ECAPA-TDNN)")

    # Write gate1_pairs.csv
    pairs_csv = args.output_dir / "gate1_pairs.csv"
    with pairs_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pair_type",
                "speaker_a",
                "file_a",
                "speaker_b",
                "file_b",
                "cosine_similarity",
                "calibration_mode",
            ],
        )
        writer.writeheader()
        writer.writerows(pair_rows)

    # Write gate1_threshold.json
    threshold_payload: Dict[str, Any] = {
        "eer_threshold": eer_thr,
        "eer_pct": metrics["eer_pct"],
        "far_at_eer_pct": metrics["far_at_eer_pct"],
        "frr_at_eer_pct": metrics["frr_at_eer_pct"],
        "roc_auc": metrics["roc_auc"],
        "mean_same_sim": metrics["mean_same_sim"],
        "mean_diff_sim": metrics["mean_diff_sim"],
        "separation_gap": metrics["separation_gap"],
        "num_speakers": num_speakers,
        "speakers": sorted(segments.keys()),
        "num_genuine_pairs": len(same_scores),
        "num_impostor_pairs": len(diff_scores),
        "calibration_mode": cal_mode,
        "bias_warning": bias_warning,
        "preliminary_warning": prelim_warning,
        "cloner_evaluation": cloner_summary,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "cli_threshold_snippet": f"--threshold {eer_thr:.4f}",
    }
    thr_json = args.output_dir / "gate1_threshold.json"
    thr_json.write_text(json.dumps(threshold_payload, indent=2) + "\n", encoding="utf-8")

    manifest_out = eu.write_run_manifest(
        output_dir=args.output_dir,
        script_name="phase0/gate1_calibrate.py",
        args_dict=vars(args),
        extra={"calibration_mode": cal_mode, "num_speakers": num_speakers, "eer_threshold": eer_thr},
    )

    print("\n================ GATE 1 CALIBRATION SUMMARY ================")
    print(f"  Calibration Mode          : {cal_mode}")
    print(f"  Speakers (N)              : {num_speakers} ({len(same_scores)} genuine / {len(diff_scores)} impostor pairs)")
    print(f"  Mean Genuine Cosine Sim   : {metrics['mean_same_sim']:.4f}")
    print(f"  Mean Impostor Cosine Sim  : {metrics['mean_diff_sim']:.4f}")
    print(f"  Separation Gap (G - I)    : {metrics['separation_gap']:+.4f}")
    print(f"  ROC-AUC                   : {metrics['roc_auc']:.4f}")
    print(f"  Calibrated EER Threshold  : {eer_thr:.4f}  (EER={metrics['eer_pct']:.2f}%, FAR={metrics['far_at_eer_pct']:.2f}%, FRR={metrics['frr_at_eer_pct']:.2f}%)")
    if cloner_summary is not None:
        print(
            f"  Cloner ASR @ thr={eer_thr:.4f}   : {cloner_summary['attack_success_rate_pct']:.1f}% "
            f"(mean sim={cloner_summary['mean_clone_sim']:.4f}, n={cloner_summary['num_clones_scored']})"
        )
    if prelim_warning:
        print(f"  Dataset Size Note         : {prelim_warning}")
    print(f"  Gate 3 CLI Flag           : --threshold {eer_thr:.4f}")
    print("============================================================")
    print(f"Saved Pairwise Scores : {pairs_csv.resolve()}")
    print(f"Saved Threshold JSON  : {thr_json.resolve()}")
    print(f"Saved Run Manifest    : {manifest_out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
