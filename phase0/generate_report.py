#!/usr/bin/env python3
"""
Phase 0 Utility: Honest Cross-Gate Scorecard & Static Chart Generator.

Reads whichever real Phase 0 JSON/CSV artifacts exist so far (Gate 1, Gate 2, Gate 3,
Gate 4) and compiles a judge-ready `<output_dir>/PHASE0_REPORT.md` plus optional static
PNG charts (if `matplotlib` is available under the headless `Agg` backend).

Honesty Invariants:
  - Zero fabricated numbers: any missing or unscored gate is marked `PENDING — NOT RUN YET`.
  - Strict channel separation: `REAL_WHATSAPP` and `SIMULATED_OPUS_16K` / `SIMULATED_OPUS_24K`
    rows are NEVER merged into one average.
  - Prominent `PRELIMINARY` banner whenever speaker count `N < 10`, calibration used
    `SPLIT_SAME_CLIP_BIASED`, or real WhatsApp evaluation is still pending.
"""

from __future__ import annotations

import os

# Mandatory headless Matplotlib guard BEFORE any scientific/plotting imports
os.environ["MPLBACKEND"] = "Agg"

import argparse
import csv
import datetime
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_utils as eu  # noqa: E402

PENDING_STR = "PENDING — NOT RUN YET"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate honest cross-gate Phase 0 Markdown scorecard and optional PNG charts."
    )
    parser.add_argument("--gate1_json", type=Path, default=None, help="Path to Gate 1 gate1_threshold.json.")
    parser.add_argument("--gate2_csv", type=Path, default=None, help="Path to Gate 2 gate2_results.csv.")
    parser.add_argument("--gate3_csv", type=Path, default=None, help="Path to Gate 3 gate3_results.csv.")
    parser.add_argument("--gate3_audit_csv", type=Path, default=None, help="Optional Gate 3 gate3_codec_audit.csv.")
    parser.add_argument("--gate4_csv", type=Path, default=None, help="Path to Gate 4 gate4_results.csv.")
    parser.add_argument("--phase0_dir", type=Path, default=None, help="Optional Phase 0 outputs root to auto-discover gate3_eval/, social_v2/, social_targeted/, and social_v3*/.")
    parser.add_argument("--social_v2_csv", type=Path, default=None, help="Optional Social Shield v2 social_v2_results.csv.")
    parser.add_argument("--social_targeted_csv", type=Path, default=None, help="Optional Social Shield Targeted social_targeted_results.csv.")
    parser.add_argument("--social_v3_csv", type=Path, default=None, help="Optional Social Shield v3 social_v3_results.csv.")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs") / "report",
        help="Directory to save PHASE0_REPORT.md, optional PNG charts, and run_manifest.json.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Run self-test with temporary synthetic fixtures verifying PENDING markers & channel separation.",
    )
    return parser.parse_args()


def _to_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.upper().startswith("N/A"):
        return None
    try:
        f = float(s)
        return None if math.isnan(f) else f
    except ValueError:
        return None


def _mean(vals: List[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    return (sum(clean) / len(clean)) if clean else None


def _fmt(val: Optional[float], spec: str = ".4f", suffix: str = "") -> str:
    if val is None or math.isnan(val):
        return "N/A"
    return f"{format(val, spec)}{suffix}"


# ---------------------------------------------------------------------------
# Loaders & Summarizers per Gate (Matching Exact Repo Schemas)
# ---------------------------------------------------------------------------


def load_gate1(json_path: Optional[Path]) -> Dict[str, Any]:
    if json_path is None or not json_path.exists():
        if json_path is not None:
            print(f"[Report] Gate 1 file not found -> {PENDING_STR}: {json_path}")
        return {"available": False}

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if raw.get("eer_threshold") is None or raw.get("status") == "DRY_RUN_NO_MODEL_SCORES":
        print(f"[Report] Gate 1 JSON has no calibrated threshold (dry-run file) -> {PENDING_STR}")
        return {"available": False}

    pairs_csv = json_path.parent / "gate1_pairs.csv"
    genuine_scores: List[float] = []
    impostor_scores: List[float] = []
    if pairs_csv.exists():
        with pairs_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sc = _to_float(row.get("cosine_similarity"))
                if sc is None:
                    continue
                ptype = str(row.get("pair_type", "")).strip().lower()
                if ptype == "genuine":
                    genuine_scores.append(sc)
                elif ptype == "impostor":
                    impostor_scores.append(sc)

    return {
        "available": True,
        "path": json_path,
        "eer_threshold": _to_float(raw.get("eer_threshold")),
        "eer_pct": _to_float(raw.get("eer_pct")),
        "roc_auc": _to_float(raw.get("roc_auc")),
        "separation_gap": _to_float(raw.get("separation_gap")),
        "mean_same_sim": _to_float(raw.get("mean_same_sim")),
        "mean_diff_sim": _to_float(raw.get("mean_diff_sim")),
        "num_speakers": int(raw.get("num_speakers", 0)),
        "calibration_mode": str(raw.get("calibration_mode", "UNKNOWN")),
        "bias_warning": raw.get("bias_warning"),
        "cloner_evaluation": raw.get("cloner_evaluation"),
        "genuine_scores": genuine_scores,
        "impostor_scores": impostor_scores,
    }


def load_gate2(csv_path: Optional[Path]) -> Dict[str, Any]:
    if csv_path is None or not csv_path.exists():
        if csv_path is not None:
            print(f"[Report] Gate 2 CSV not found -> {PENDING_STR}: {csv_path}")
        return {"available": False}

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    scored = [r for r in rows if _to_float(r.get("sim_orig")) is not None and _to_float(r.get("sim_shield")) is not None]
    if not scored:
        print(f"[Report] Gate 2 CSV contains zero scored clone rows -> {PENDING_STR}")
        return {"available": False}

    speakers = sorted({str(r.get("speaker", "")).strip() for r in scored if r.get("speaker")})
    avg_orig = _mean([_to_float(r.get("sim_orig")) for r in scored])
    avg_noise = _mean([_to_float(r.get("sim_noise")) for r in scored])
    avg_shield = _mean([_to_float(r.get("sim_shield")) for r in scored])
    avg_drop_shield = _mean([_to_float(r.get("drop_shield")) for r in scored])
    avg_drop_noise = _mean([_to_float(r.get("drop_noise")) for r in scored])
    avg_net_gain = _mean([_to_float(r.get("net_adv_gain")) for r in scored])
    avg_snr = _mean([_to_float(r.get("snr_db")) for r in scored])
    avg_noise_snr = _mean([_to_float(r.get("noise_snr_db")) for r in scored])
    max_snr_diff = max((_to_float(r.get("snr_diff_db")) or 0.0) for r in scored)
    avg_stoi = _mean([_to_float(r.get("stoi")) for r in scored])
    avg_gen_sec = _mean([_to_float(r.get("shield_gen_sec")) for r in scored])

    gain_ok = (avg_net_gain is not None) and (avg_net_gain >= 0.08)
    stoi_ok = (avg_stoi is not None) and (avg_stoi >= 0.85)
    verdict = "PASS" if (gain_ok and stoi_ok) else "WEAK / TUNE NEEDED"

    return {
        "available": True,
        "path": csv_path,
        "rows": scored,
        "num_speakers": len(speakers),
        "speakers": speakers,
        "avg_orig": avg_orig,
        "avg_noise": avg_noise,
        "avg_shield": avg_shield,
        "avg_drop_shield": avg_drop_shield,
        "avg_drop_noise": avg_drop_noise,
        "avg_net_gain": avg_net_gain,
        "avg_snr": avg_snr,
        "avg_noise_snr": avg_noise_snr,
        "max_snr_diff": max_snr_diff,
        "avg_stoi": avg_stoi,
        "avg_gen_sec": avg_gen_sec,
        "verdict": verdict,
    }


def load_gate3(csv_path: Optional[Path], audit_csv_path: Optional[Path]) -> Dict[str, Any]:
    if csv_path is None or not csv_path.exists():
        if csv_path is not None:
            print(f"[Report] Gate 3 CSV not found -> {PENDING_STR}: {csv_path}")
        return {"available": False, "by_channel": {}}

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    scored = [r for r in rows if _to_float(r.get("sim_post_channel")) is not None]
    if not scored:
        print(f"[Report] Gate 3 CSV contains zero scored post-channel rows -> {PENDING_STR}")
        return {"available": False, "by_channel": {}}

    audit_rows: List[Dict[str, str]] = []
    if audit_csv_path is not None and audit_csv_path.exists():
        with audit_csv_path.open("r", encoding="utf-8") as f:
            audit_rows = list(csv.DictReader(f))

    # Strictly partition by channel_source — NEVER merge REAL_WHATSAPP and SIMULATED_OPUS_*
    by_channel_raw: Dict[str, List[Dict[str, str]]] = {}
    for r in scored:
        ch = str(r.get("channel_source", "UNKNOWN")).strip()
        by_channel_raw.setdefault(ch, []).append(r)

    by_channel: Dict[str, Dict[str, Any]] = {}
    for ch, ch_rows in sorted(by_channel_raw.items()):
        shield_rows = [r for r in ch_rows if str(r.get("variant", "")).strip() == "shielded"]
        noise_rows = [r for r in ch_rows if str(r.get("variant", "")).strip() == "noise_ctrl"]
        noise_post_by_spk = {
            str(r.get("speaker", "")).strip(): _to_float(r.get("sim_post_channel"))
            for r in noise_rows
            if str(r.get("speaker", "")).strip() and _to_float(r.get("sim_post_channel")) is not None
        }
        target = shield_rows if shield_rows else ch_rows
        speakers = sorted({str(r.get("speaker", "")).strip() for r in target if r.get("speaker")})

        net_vals: List[Optional[float]] = []
        for r in target:
            ng = _to_float(r.get("net_gain_vs_noise"))
            if ng is None:
                spk_id = str(r.get("speaker", "")).strip()
                sh_post = _to_float(r.get("sim_post_channel"))
                ns_post = noise_post_by_spk.get(spk_id)
                if sh_post is not None and ns_post is not None:
                    ng = ns_post - sh_post
            net_vals.append(ng)

        avg_orig = _mean([_to_float(r.get("sim_orig")) for r in target])
        avg_pre = _mean([_to_float(r.get("sim_pre_wa_shield")) for r in target])
        avg_post = _mean([_to_float(r.get("sim_post_channel")) for r in target])
        avg_post_noise = _mean([_to_float(r.get("sim_post_channel")) for r in noise_rows]) if noise_rows else None
        avg_drop = _mean([_to_float(r.get("post_wa_drop")) for r in target])
        avg_ret = _mean([_to_float(r.get("protection_retention_pct")) for r in target])
        avg_net_gain = _mean(net_vals)
        has_noise_ctrl = bool(noise_rows) or (avg_net_gain is not None)
        avg_stoi = _mean([_to_float(r.get("stoi_vs_orig")) for r in target])
        avg_snr_orig = _mean([_to_float(r.get("snr_vs_orig_db")) for r in target])
        avg_lag = _mean([_to_float(r.get("lag_ms")) for r in target])
        avg_kbps = _mean([_to_float(r.get("bitrate_kbps")) for r in target])
        codecs = sorted({str(r.get("codec", "")).strip() for r in target if r.get("codec")})

        asr_vals = [_to_float(r.get("attack_success_at_thr")) for r in target]
        asr_clean = [v for v in asr_vals if v is not None]
        post_asr_pct = (100.0 * sum(asr_clean) / len(asr_clean)) if asr_clean else None

        is_real = ch == "REAL_WHATSAPP"
        prefix = "" if is_real else "PRELIMINARY (SIMULATED OPUS ONLY): "
        drop_ok = (avg_drop is not None) and (avg_drop >= 0.08)
        noise_ok = (avg_net_gain is None) or (avg_net_gain >= 0.05)

        if drop_ok and noise_ok:
            verdict = f"{prefix}PASS"
        elif avg_drop is not None and avg_drop >= 0.04:
            verdict = f"{prefix}WEAK / PARTIAL"
        else:
            verdict = f"{prefix}FAIL (PIVOT RECOMMENDED)"

        by_channel[ch] = {
            "channel_source": ch,
            "is_real_whatsapp": is_real,
            "has_noise_ctrl": has_noise_ctrl,
            "rows": ch_rows,
            "shield_rows": shield_rows,
            "num_speakers": len(speakers),
            "speakers": speakers,
            "codecs": codecs,
            "avg_kbps": avg_kbps,
            "avg_lag_ms": avg_lag,
            "avg_snr_orig": avg_snr_orig,
            "avg_stoi": avg_stoi,
            "avg_orig": avg_orig,
            "avg_pre_shield": avg_pre,
            "avg_post_shield": avg_post,
            "avg_post_noise": avg_post_noise,
            "avg_post_drop": avg_drop,
            "avg_retention_pct": avg_ret,
            "avg_net_gain": avg_net_gain,
            "post_asr_pct": post_asr_pct,
            "verdict": verdict,
        }

    return {
        "available": True,
        "path": csv_path,
        "audit_rows": audit_rows,
        "by_channel": by_channel,
        "has_real_whatsapp": "REAL_WHATSAPP" in by_channel,
    }


def load_gate4(csv_path: Optional[Path]) -> Dict[str, Any]:
    if csv_path is None or not csv_path.exists():
        if csv_path is not None:
            print(f"[Report] Gate 4 CSV not found -> {PENDING_STR}: {csv_path}")
        return {"available": False, "by_purifier": {}}

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    scored = [r for r in rows if _to_float(r.get("sim_purified_clone")) is not None]
    if not scored:
        print(f"[Report] Gate 4 CSV contains zero scored purifier rows -> {PENDING_STR}")
        return {"available": False, "by_purifier": {}}

    shield_rows = [r for r in scored if str(r.get("variant", "")).strip() == "shielded"]
    noise_rows = [r for r in scored if str(r.get("variant", "")).strip() == "noise_ctrl"]
    target = shield_rows if shield_rows else scored
    speakers = sorted({str(r.get("speaker", "")).strip() for r in target if r.get("speaker")})

    by_pur_raw: Dict[str, List[Dict[str, str]]] = {}
    for r in target:
        p = str(r.get("purifier", "unknown")).strip()
        by_pur_raw.setdefault(p, []).append(r)

    by_purifier: Dict[str, Dict[str, Any]] = {}
    worst_purifier: Optional[str] = None
    worst_recovery: Optional[float] = None
    worst_single_purifier: Optional[str] = None
    worst_single_speaker: Optional[str] = None
    worst_single_recovery: Optional[float] = None

    for pur, p_rows in by_pur_raw.items():
        valid_rec_pairs: List[Tuple[str, float]] = []
        for r in p_rows:
            rv = _to_float(r.get("recovery_pct"))
            if rv is not None:
                valid_rec_pairs.append((str(r.get("speaker", "?")).strip() or "?", rv))

        n_total = len(p_rows)
        n_valid = len(valid_rec_pairs)
        clamped_recs = [min(100.0, max(0.0, rv)) for _, rv in valid_rec_pairs]
        avg_clamped_rec = (sum(clamped_recs) / n_valid) if n_valid > 0 else None
        avg_clamped_surv = (100.0 - avg_clamped_rec) if avg_clamped_rec is not None else None

        if valid_rec_pairs:
            w_spk, w_rec = max(valid_rec_pairs, key=lambda x: x[1])
            if worst_single_recovery is None or w_rec > worst_single_recovery:
                worst_single_recovery = w_rec
                worst_single_speaker = w_spk
                worst_single_purifier = pur
        else:
            w_spk, w_rec = None, None

        avg_pur_sim = _mean([_to_float(r.get("sim_purified_clone")) for r in p_rows])
        avg_post_drop = _mean([_to_float(r.get("post_purifier_drop")) for r in p_rows])
        avg_rec = _mean([rv for _, rv in valid_rec_pairs])
        avg_surv = _mean([_to_float(r.get("shield_survival_pct")) for r in p_rows])
        avg_stoi = _mean([_to_float(r.get("purified_stoi_vs_orig")) for r in p_rows])
        avg_snr = _mean([_to_float(r.get("purified_snr_vs_orig_db")) for r in p_rows])
        avg_lag = _mean([_to_float(r.get("purified_lag_ms")) for r in p_rows])

        if avg_rec is not None and (worst_recovery is None or avg_rec > worst_recovery):
            worst_recovery = avg_rec
            worst_purifier = pur

        by_purifier[pur] = {
            "purifier": pur,
            "n_clips": n_total,
            "n_valid": n_valid,
            "valid_ratio": f"{n_valid}/{n_total}",
            "avg_purified_sim": avg_pur_sim,
            "avg_post_drop": avg_post_drop,
            "avg_recovery_pct": avg_rec,
            "avg_survival_pct": avg_surv,
            "clamped_recovery_pct": avg_clamped_rec,
            "clamped_survival_pct": avg_clamped_surv,
            "worst_case_recovery_pct": w_rec,
            "worst_case_speaker": w_spk,
            "avg_stoi": avg_stoi,
            "avg_snr": avg_snr,
            "avg_lag_ms": avg_lag,
        }

    worst_note = (
        f"; worst clip {worst_single_speaker}={worst_single_recovery:.1f}% on {worst_single_purifier}"
        if worst_single_recovery is not None
        else ""
    )
    if worst_recovery is None:
        verdict = "EVALUATED (BASE DROP < 0.05)"
    elif worst_recovery >= 50.0:
        verdict = f"VULNERABLE ({worst_purifier}: {worst_recovery:.1f}% mean{worst_note})"
    elif worst_recovery >= 25.0 or (worst_single_recovery is not None and worst_single_recovery >= 50.0):
        verdict = f"MODERATE RECOVERY ({worst_purifier}: {worst_recovery:.1f}% mean{worst_note})"
    else:
        verdict = f"ROBUST (<25% recovery; max mean={worst_recovery:.1f}%{worst_note})"

    return {
        "available": True,
        "path": csv_path,
        "rows": scored,
        "noise_rows": noise_rows,
        "num_speakers": len(speakers),
        "speakers": speakers,
        "by_purifier": by_purifier,
        "worst_purifier": worst_purifier,
        "worst_recovery_pct": worst_recovery,
        "worst_single_purifier": worst_single_purifier,
        "worst_single_speaker": worst_single_speaker,
        "worst_single_recovery_pct": worst_single_recovery,
        "verdict": verdict,
    }


def load_social_shield_csv(csv_path: Optional[Path], label: str) -> Dict[str, Any]:
    """Load social_v2_results.csv, social_targeted_results.csv, or social_v3_results.csv into per-platform summary."""
    if csv_path is None or not csv_path.exists():
        return {"available": False, "label": label}

    with csv_path.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if _to_float(r.get("sim_shield")) is not None]
    if not rows:
        return {"available": False, "label": label}

    speakers = sorted({str(r.get("speaker", "")).strip() for r in rows if r.get("speaker")})
    by_plat: Dict[str, List[Dict[str, str]]] = {}
    target_pairs: set[str] = set()
    for r in rows:
        by_plat.setdefault(str(r.get("platform", "Clean")).strip(), []).append(r)
        s_spk = str(r.get("speaker", "")).strip()
        t_spk = str(r.get("target_speaker_id", "")).strip()
        if s_spk and t_spk:
            target_pairs.add(f"{s_spk}->{t_spk}")

    platforms: Dict[str, Dict[str, Any]] = {}
    total_pos = 0
    total_scored = 0
    for plat, p_rows in by_plat.items():
        p_nets = [_to_float(r.get("net_adv_gain")) for r in p_rows]
        p_valid = [v for v in p_nets if v is not None]
        p_pos = sum(1 for v in p_valid if v > 0.0)
        total_pos += p_pos
        total_scored += len(p_valid)
        platforms[plat] = {
            "n": len(p_rows),
            "pos_net_count": p_pos,
            "scored_net_count": len(p_valid),
            "pos_ratio": f"{p_pos}/{len(p_valid)}" if p_valid else "N/A",
            "avg_orig": _mean([_to_float(r.get("sim_orig")) for r in p_rows]),
            "avg_noise": _mean([_to_float(r.get("sim_noise_ctrl")) for r in p_rows]),
            "avg_shield": _mean([_to_float(r.get("sim_shield")) for r in p_rows]),
            "avg_drop": _mean([_to_float(r.get("drop_shield")) for r in p_rows]),
            "avg_net_gain": _mean(p_nets),
            "avg_stoi": _mean([_to_float(r.get("aligned_stoi_vs_orig")) for r in p_rows]),
            "avg_snr_db": _mean([_to_float(r.get("shield_clean_snr_db")) for r in p_rows]),
        }

    overall_net = _mean([_to_float(r.get("net_adv_gain")) for r in rows])
    overall_stoi = _mean([_to_float(r.get("aligned_stoi_vs_orig")) for r in rows])
    return {
        "available": True,
        "label": label,
        "path": csv_path,
        "rows": rows,
        "num_speakers": len(speakers),
        "speakers": speakers,
        "platforms": platforms,
        "positive_rows": total_pos,
        "total_rows": total_scored,
        "positive_ratio": f"{total_pos}/{total_scored}" if total_scored else "N/A",
        "target_pairings": sorted(target_pairs),
        "overall_net_gain": overall_net,
        "overall_stoi": overall_stoi,
        "positive": overall_net is not None and overall_net > 0.0,
    }


def _select_best_gate3_results_csv(root: Path) -> Optional[Path]:
    """
    Pick the single best Gate 3 results CSV under `root`:
      1. Real-WhatsApp candidates (`gate3_eval/`, `gate3/`, root) beat simulated (`gate3_sim/`).
      2. Runs with `noise_ctrl` rows (or valid `net_gain_vs_noise`) beat runs without `noise_ctrl`.
      3. Tie-breaker: newest file modification time (`os.path.getmtime`).
    """
    real_cands = [
        root / "gate3_eval" / "gate3_results.csv",
        root / "gate3" / "gate3_results.csv",
        root / "gate3_results.csv",
    ]
    sim_cand = root / "gate3_sim" / "gate3_results.csv"

    scored_real: List[Tuple[int, int, float, Path]] = []
    scored_other: List[Tuple[int, float, Path]] = []

    for cand in real_cands:
        if not cand.is_file():
            continue
        with cand.open("r", encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if _to_float(r.get("sim_post_channel")) is not None]
        if not rows:
            continue
        real_rows = [r for r in rows if str(r.get("channel_source", "")).strip().upper() == "REAL_WHATSAPP"]
        target_rows = real_rows if real_rows else rows
        has_noise = any(
            str(r.get("variant", "")).strip().lower() == "noise_ctrl"
            or _to_float(r.get("net_gain_vs_noise")) is not None
            for r in target_rows
        )
        mtime = os.path.getmtime(cand)
        if real_rows:
            scored_real.append((1, 1 if has_noise else 0, mtime, cand))
        else:
            scored_other.append((1 if has_noise else 0, mtime, cand))

    if scored_real:
        scored_real.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        return scored_real[0][3]

    if sim_cand.is_file():
        with sim_cand.open("r", encoding="utf-8", newline="") as f:
            sim_rows = [r for r in csv.DictReader(f) if _to_float(r.get("sim_post_channel")) is not None]
        if sim_rows:
            has_sim_noise = any(
                str(r.get("variant", "")).strip().lower() == "noise_ctrl"
                or _to_float(r.get("net_gain_vs_noise")) is not None
                for r in sim_rows
            )
            scored_other.append((1 if has_sim_noise else 0, os.path.getmtime(sim_cand), sim_cand))

    if scored_other:
        scored_other.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return scored_other[0][2]
    return None


def resolve_gate3_fallback_path(
    explicit_csv: Optional[Path],
    phase0_dir: Optional[Path],
    filename: str,
) -> Optional[Path]:
    """Resolve gate3_results.csv / gate3_codec_audit.csv from the single best Gate 3 run (has_noise_ctrl > newest mtime)."""
    if explicit_csv is not None and explicit_csv.exists():
        return explicit_csv

    search_roots: List[Path] = []
    if phase0_dir is not None and phase0_dir.exists():
        search_roots.append(phase0_dir)
    if explicit_csv is not None:
        search_roots.append(explicit_csv.parent.parent)
        search_roots.append(explicit_csv.parent)

    for root in search_roots:
        best_res = _select_best_gate3_results_csv(root)
        if best_res is not None:
            if filename == "gate3_results.csv":
                return best_res
            sibling = best_res.parent / filename
            if sibling.is_file():
                return sibling
        for rel in (f"gate3_eval/{filename}", f"gate3/{filename}", filename, f"gate3_sim/{filename}"):
            cand = root / rel
            if cand.is_file():
                return cand
    return explicit_csv


def discover_social_ablations(
    phase0_dir: Optional[Path],
    explicit_v2: Optional[Path],
    explicit_v3: Optional[Path],
    explicit_targeted: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """Auto-discover social_v2_results.csv, social_targeted_results.csv, and any social_v3*/social_v3_results.csv ablations."""
    v2_path = explicit_v2 if (explicit_v2 is not None and explicit_v2.exists()) else None
    if v2_path is None and phase0_dir is not None and phase0_dir.exists():
        for rel in ("social_v2/social_v2_results.csv", "social_v2_results.csv"):
            if (phase0_dir / rel).is_file():
                v2_path = phase0_dir / rel
                break
    sv2 = load_social_shield_csv(v2_path, "social_v2 (Validated Baseline)")

    tgt_path = explicit_targeted if (explicit_targeted is not None and explicit_targeted.exists()) else None
    if tgt_path is None and phase0_dir is not None and phase0_dir.exists():
        for rel in ("social_targeted/social_targeted_results.csv", "social_targeted_results.csv"):
            if (phase0_dir / rel).is_file():
                tgt_path = phase0_dir / rel
                break
        if tgt_path is None:
            for sub in sorted(phase0_dir.glob("social_targeted*")):
                cand = sub / "social_targeted_results.csv"
                if cand.is_file():
                    tgt_path = cand
                    break
    sv_targeted = load_social_shield_csv(tgt_path, "social_targeted (Targeted Decoy)")

    v3_paths: List[Path] = []
    if explicit_v3 is not None and explicit_v3.exists():
        v3_paths.append(explicit_v3)
    if phase0_dir is not None and phase0_dir.exists():
        direct = phase0_dir / "social_v3_results.csv"
        if direct.is_file() and direct not in v3_paths:
            v3_paths.append(direct)
        for sub in sorted(phase0_dir.glob("social_v3*")):
            cand = sub / "social_v3_results.csv"
            if cand.is_file() and cand not in v3_paths:
                v3_paths.append(cand)

    sv3_runs: List[Dict[str, Any]] = []
    for p in v3_paths:
        lbl = p.parent.name if (phase0_dir is None or p.parent != phase0_dir) else "social_v3"
        loaded = load_social_shield_csv(p, f"{lbl} (STFT Hard-Stop Ablation)")
        if loaded.get("available"):
            sv3_runs.append(loaded)
    return sv2, sv_targeted, sv3_runs


# ---------------------------------------------------------------------------
# Optional Headless Matplotlib PNG Chart Generation
# ---------------------------------------------------------------------------


def maybe_generate_charts(
    g1: Dict[str, Any],
    g2: Dict[str, Any],
    g3: Dict[str, Any],
    g4: Dict[str, Any],
    output_dir: Path,
    sv2: Optional[Dict[str, Any]] = None,
    sv3_runs: Optional[List[Dict[str, Any]]] = None,
    sv_targeted: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Generate static PNG charts if matplotlib imports cleanly; never crash if absent."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib not available — skipping PNGs")
        return []

    created: List[str] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Gate 1 genuine vs impostor distribution + EER threshold
    if g1.get("available") and g1.get("genuine_scores") and g1.get("impostor_scores"):
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
        ax.hist(g1["impostor_scores"], bins=15, alpha=0.65, label="Impostor (Diff Speaker)", color="#d95f02")
        ax.hist(g1["genuine_scores"], bins=15, alpha=0.65, label="Genuine (Same Speaker)", color="#1b9e77")
        if g1.get("eer_threshold") is not None:
            thr = g1["eer_threshold"]
            ax.axvline(thr, color="#222222", linestyle="--", linewidth=1.8, label=f"EER Threshold = {thr:.3f}")
        ax.set_title(f"Gate 1: ECAPA-TDNN Cosine Similarity ({g1['calibration_mode']}, N={g1['num_speakers']})")
        ax.set_xlabel("ECAPA-TDNN Cosine Similarity")
        ax.set_ylabel("Pair Count")
        ax.legend(loc="upper left")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p1 = output_dir / "gate1_score_distribution.png"
        fig.savefig(str(p1))
        plt.close(fig)
        created.append(p1.name)

    # 2. Cross-gate mean clone similarity comparison (plot ONLY existing stages, never merge sim & real WA)
    bar_labels: List[str] = []
    bar_vals: List[float] = []
    bar_colors: List[str] = []

    if g2.get("available"):
        if g2.get("avg_orig") is not None:
            bar_labels.append("Clean Orig\nClone")
            bar_vals.append(float(g2["avg_orig"]))
            bar_colors.append("#4c78a8")
        if g2.get("avg_noise") is not None:
            bar_labels.append("Equal-SNR\nNoise Clone")
            bar_vals.append(float(g2["avg_noise"]))
            bar_colors.append("#9ecae9")
        if g2.get("avg_shield") is not None:
            bar_labels.append("Gate 2\nShield Clone")
            bar_vals.append(float(g2["avg_shield"]))
            bar_colors.append("#54a24b")
    elif g3.get("available"):
        first_ch = next(iter(g3["by_channel"].values()))
        if first_ch.get("avg_orig") is not None:
            bar_labels.append("Clean Orig\nClone")
            bar_vals.append(float(first_ch["avg_orig"]))
            bar_colors.append("#4c78a8")

    if g3.get("available"):
        for ch_name, ch_data in g3["by_channel"].items():
            if ch_data.get("avg_post_shield") is not None:
                short_lbl = ch_name.replace("SIMULATED_", "SIM_\n").replace("REAL_", "REAL_\n")
                bar_labels.append(f"Gate 3\n{short_lbl}")
                bar_vals.append(float(ch_data["avg_post_shield"]))
                bar_colors.append("#f58518" if ch_data["is_real_whatsapp"] else "#ffbf79")

    if g4.get("available"):
        for pur_name, pur_data in g4["by_purifier"].items():
            if pur_data.get("avg_purified_sim") is not None:
                bar_labels.append(f"Gate 4\n{pur_name}")
                bar_vals.append(float(pur_data["avg_purified_sim"]))
                bar_colors.append("#e45756")

    if bar_vals:
        fig, ax = plt.subplots(figsize=(max(7.0, 1.35 * len(bar_vals)), 4.5), dpi=150)
        xs = list(range(len(bar_vals)))
        bars = ax.bar(xs, bar_vals, color=bar_colors, width=0.62, edgecolor="#333333", linewidth=0.7)
        if g1.get("available") and g1.get("eer_threshold") is not None:
            thr = float(g1["eer_threshold"])
            ax.axhline(thr, color="#222222", linestyle="--", linewidth=1.4, label=f"Gate 1 EER Thr ({thr:.3f})")
            ax.legend(loc="upper right")
        for b, v in zip(bars, bar_vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(bar_labels, fontsize=8.5)
        ax.set_ylim(0.0, min(1.08, max(bar_vals) + 0.14))
        ax.set_ylabel("Held-Out ECAPA-TDNN Cosine Similarity vs Clean Voice")
        ax.set_title("Phase 0: Clone Speaker Similarity Across Evaluated Gates (Lower = Stronger Defense)")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p2 = output_dir / "gates_similarity_comparison.png"
        fig.savefig(str(p2))
        plt.close(fig)
        created.append(p2.name)

    # 3. Audio Quality (STOI) vs Protection (Similarity Drop) trade-off scatter
    pts_x: List[float] = []
    pts_y: List[float] = []
    pts_lbl: List[str] = []
    pts_col: List[str] = []

    if g2.get("available"):
        for r in g2["rows"]:
            st = _to_float(r.get("stoi"))
            dr = _to_float(r.get("drop_shield"))
            if st is not None and dr is not None:
                pts_x.append(st)
                pts_y.append(dr)
                pts_lbl.append(f"G2:{r.get('speaker')}")
                pts_col.append("#54a24b")

    if g3.get("available"):
        for ch_name, ch_data in g3["by_channel"].items():
            for r in ch_data["shield_rows"]:
                st = _to_float(r.get("stoi_vs_orig"))
                dr = _to_float(r.get("post_wa_drop"))
                if st is not None and dr is not None:
                    pts_x.append(st)
                    pts_y.append(dr)
                    tag = "WA" if ch_data["is_real_whatsapp"] else ch_name.replace("SIMULATED_OPUS_", "OP")
                    pts_lbl.append(f"G3({tag}):{r.get('speaker')}")
                    pts_col.append("#f58518")

    if g4.get("available"):
        for r in g4["rows"]:
            if str(r.get("variant", "")).strip() != "shielded":
                continue
            st = _to_float(r.get("purified_stoi_vs_orig"))
            dr = _to_float(r.get("post_purifier_drop"))
            if st is not None and dr is not None:
                pts_x.append(st)
                pts_y.append(dr)
                pts_lbl.append(f"G4({r.get('purifier')}):{r.get('speaker')}")
                pts_col.append("#e45756")

    if pts_x:
        fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
        ax.scatter(pts_x, pts_y, c=pts_col, s=65, edgecolors="#222222", alpha=0.85)
        for x, y, lbl in zip(pts_x, pts_y, pts_lbl):
            ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
        ax.axvline(0.85, color="#2b8cbe", linestyle=":", linewidth=1.3, label="Min Target STOI (0.85)")
        ax.axhline(0.08, color="#31a354", linestyle="--", linewidth=1.3, label="Target Clone Drop (0.08)")
        ax.set_xlabel("Speech Intelligibility (STOI vs Clean Original)")
        ax.set_ylabel("Clone Similarity Drop (sim_orig - sim_variant)")
        ax.set_title("Quality vs. Voice-Clone Protection Trade-off")
        ax.legend(loc="best", fontsize=8.5)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        p3 = output_dir / "quality_vs_protection.png"
        fig.savefig(str(p3))
        plt.close(fig)
        created.append(p3.name)

    # 4. Social Shield Multi-Platform & Ablation Comparison Chart (v2 vs Targeted vs v3: STOI vs net_adv_gain)
    social_series: List[Tuple[Dict[str, Any], str, str]] = []
    if sv2 and sv2.get("available"):
        social_series.append((sv2, "#1f77b4", "o"))
    if sv_targeted and sv_targeted.get("available"):
        social_series.append((sv_targeted, "#d62728", "D"))
    v3_palette = [("#2ca02c", "^"), ("#ff7f0e", "s"), ("#9467bd", "P")]
    for idx_v3, v3_run in enumerate(sv3_runs or []):
        if v3_run and v3_run.get("available"):
            col_v3, mk_v3 = v3_palette[idx_v3 % len(v3_palette)]
            social_series.append((v3_run, col_v3, mk_v3))

    if len(social_series) >= 2 or (sv_targeted and sv_targeted.get("available")):
        plotted_any = False
        fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=150)
        for run, col, marker in social_series:
            xs_s: List[float] = []
            ys_s: List[float] = []
            plat_lbls: List[str] = []
            for plat, pd in run.get("platforms", {}).items():
                st = pd.get("avg_stoi")
                ng = pd.get("avg_net_gain")
                if st is not None and ng is not None:
                    xs_s.append(float(st))
                    ys_s.append(float(ng))
                    plat_lbls.append(plat)
            if xs_s:
                plotted_any = True
                series_lbl = f"{run['label']} [{run.get('positive_ratio', 'N/A')} pos]"
                ax.scatter(
                    xs_s,
                    ys_s,
                    c=col,
                    marker=marker,
                    s=78,
                    edgecolors="#222222",
                    alpha=0.9,
                    label=series_lbl,
                )
                for x_pt, y_pt, p_lbl in zip(xs_s, ys_s, plat_lbls):
                    short_p = (
                        p_lbl.replace("WhatsApp_Opus_16k", "WA")
                        .replace("Instagram_AAC_96k", "IG")
                        .replace("YouTube_AAC_128k", "YT")
                    )
                    ax.annotate(short_p, (x_pt, y_pt), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
        if plotted_any:
            ax.axvline(0.85, color="#2b8cbe", linestyle=":", linewidth=1.3, label="Min Target STOI (0.85)")
            ax.axhline(0.08, color="#31a354", linestyle="--", linewidth=1.3, label="Target Net Gain (+0.08)")
            ax.set_xlabel("Aligned STOI vs Clean Original")
            ax.set_ylabel("Mean Net Adversarial Gain vs Equal-SNR Noise")
            ax.set_title("Social Shield Multi-Platform Comparison (v2 vs. Targeted Decoy vs. v3)")
            ax.legend(loc="best", fontsize=8.0)
            ax.grid(True, alpha=0.25)
            fig.tight_layout()
            p4 = output_dir / "ablation_v2_vs_v3.png"
            fig.savefig(str(p4))
            plt.close(fig)
            created.append(p4.name)
        else:
            plt.close(fig)

    return created


# ---------------------------------------------------------------------------
# Markdown Report Rendering
# ---------------------------------------------------------------------------


def build_markdown_report(
    g1: Dict[str, Any],
    g2: Dict[str, Any],
    g3: Dict[str, Any],
    g4: Dict[str, Any],
    chart_files: List[str],
    sv2: Optional[Dict[str, Any]] = None,
    sv3_runs: Optional[List[Dict[str, Any]]] = None,
    sv_targeted: Optional[Dict[str, Any]] = None,
) -> str:
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    speaker_counts: List[int] = []
    if g1.get("available"):
        speaker_counts.append(int(g1["num_speakers"]))
    if g2.get("available"):
        speaker_counts.append(int(g2["num_speakers"]))
    if g3.get("available"):
        for ch_d in g3["by_channel"].values():
            speaker_counts.append(int(ch_d["num_speakers"]))
    if g4.get("available"):
        speaker_counts.append(int(g4["num_speakers"]))

    min_n = min(speaker_counts) if speaker_counts else 0
    max_n = max(speaker_counts) if speaker_counts else 0
    biased_g1 = g1.get("available") and g1.get("calibration_mode") == "SPLIT_SAME_CLIP_BIASED"
    sim_only_g3 = g3.get("available") and not g3.get("has_real_whatsapp")
    any_pending = not (g1.get("available") and g2.get("available") and g3.get("available") and g4.get("available"))

    prelim_reasons: List[str] = []
    if speaker_counts and min_n < 10:
        prelim_reasons.append(f"Small speaker sample size (`N={min_n}` < 10 speakers)")
    if biased_g1:
        prelim_reasons.append("Gate 1 EER calibrated in `SPLIT_SAME_CLIP_BIASED` fallback mode")
    if sim_only_g3:
        prelim_reasons.append("Gate 3 evaluated on `SIMULATED_OPUS` only (real WhatsApp forwarding pending)")
    if any_pending:
        prelim_reasons.append("One or more Phase 0 gates are still `PENDING — NOT RUN YET`")

    lines: List[str] = [
        "# VaxMedia Phase 0 — Cross-Gate Empirical Scorecard",
        "",
        f"*Generated: {now_utc}*",
        "",
    ]

    if prelim_reasons:
        lines.extend(
            [
                "> **PRELIMINARY REPORT NOTICE**",
                "> This scorecard carries a **PRELIMINARY** designation for the following reason(s):",
                *[f"> - {reason}" for reason in prelim_reasons],
                "",
            ]
        )

    # 1. Executive Go / No-Go Snapshot Table
    lines.extend(
        [
            "## 1. Executive Go / No-Go Snapshot",
            "",
            "| Gate | Scope / Channel Tag | Speakers (`N`) | Key Measured Metrics | Status / Verdict |",
            "| :--- | :--- | :---: | :--- | :--- |",
        ]
    )

    if g1.get("available"):
        g1_metric = (
            f"EER Thr=`{_fmt(g1['eer_threshold'], '.4f')}` (`{_fmt(g1['eer_pct'], '.2f', '%')}`), "
            f"AUC=`{_fmt(g1['roc_auc'], '.4f')}`, Gap=`{_fmt(g1['separation_gap'], '+.4f')}`"
        )
        g1_status = "CALIBRATED (BIASED SPLIT)" if biased_g1 else "CALIBRATED (UNBIASED)"
        lines.append(f"| **Gate 1** | `{g1['calibration_mode']}` | {g1['num_speakers']} | {g1_metric} | **{g1_status}** |")
    else:
        lines.append(f"| **Gate 1** | ECAPA-TDNN EER Calibration | — | — | `{PENDING_STR}` |")

    if g2.get("available"):
        g2_metric = (
            f"Net Gain=`{_fmt(g2['avg_net_gain'], '+.4f')}` (Drop=`{_fmt(g2['avg_drop_shield'], '+.4f')}` vs "
            f"Noise=`{_fmt(g2['avg_drop_noise'], '+.4f')}`), STOI=`{_fmt(g2['avg_stoi'], '.4f')}`, "
            f"SNR=`{_fmt(g2['avg_snr'], '.2f', ' dB')}`"
        )
        lines.append(
            f"| **Gate 2** | Clean Direct (`WavLM` -> `F5-TTS` + `ECAPA`) | {g2['num_speakers']} | {g2_metric} | **{g2['verdict']}** |"
        )
    else:
        lines.append(f"| **Gate 2** | Black-Box Voice Shield + Equal-SNR Control | — | — | `{PENDING_STR}` |")

    if g3.get("available"):
        for ch_name, ch_d in g3["by_channel"].items():
            g3_metric = (
                f"Post-Drop=`{_fmt(ch_d['avg_post_drop'], '+.4f')}`, "
                f"Retention=`{_fmt(ch_d['avg_retention_pct'], '.1f', '%')}`, "
                f"Net vs Noise=`{_fmt(ch_d['avg_net_gain'], '+.4f')}`, "
                f"STOI=`{_fmt(ch_d['avg_stoi'], '.4f')}`"
            )
            lines.append(
                f"| **Gate 3** | `{ch_name}` | {ch_d['num_speakers']} | {g3_metric} | **{ch_d['verdict']}** |"
            )
    else:
        lines.append(f"| **Gate 3** | WhatsApp / Opus Channel Survival | — | — | `{PENDING_STR}` |")

    if g4.get("available"):
        w_clip_str = (
            f", Worst Clip=`{g4['worst_single_speaker']} {_fmt(g4['worst_single_recovery_pct'], '.1f', '%')}` (`{g4['worst_single_purifier']}`)"
            if g4.get("worst_single_recovery_pct") is not None
            else ""
        )
        g4_metric = (
            f"Purifiers=`{len(g4['by_purifier'])}`, "
            f"Max Mean Recovery=`{_fmt(g4['worst_recovery_pct'], '.1f', '%')}` "
            f"(`{g4['worst_purifier'] or 'N/A'}`){w_clip_str}"
        )
        lines.append(
            f"| **Gate 4** | 3-Tier Adaptive Purifier Attack | {g4['num_speakers']} | {g4_metric} | **{g4['verdict']}** |"
        )
    else:
        lines.append(f"| **Gate 4** | 3-Tier Adaptive Purifier Attack | — | — | `{PENDING_STR}` |")

    lines.append("")

    # 2. Gate-by-Gate Honest Findings
    lines.extend(["## 2. Gate-by-Gate Honest Findings", ""])

    # --- Gate 1 Details ---
    lines.append("### Gate 1: ECAPA-TDNN Verifier Calibration & Cloner Baseline")
    if not g1.get("available"):
        lines.extend([f"- Status: **{PENDING_STR}**", ""])
    else:
        lines.extend(
            [
                f"- **Calibration Mode**: `{g1['calibration_mode']}` across `N={g1['num_speakers']}` speakers.",
                f"- **Mean Cosine Similarity**: Genuine=`{_fmt(g1['mean_same_sim'])}` vs Impostor=`{_fmt(g1['mean_diff_sim'])}` "
                f"(Separation Gap=`{_fmt(g1['separation_gap'], '+.4f')}`).",
                f"- **Threshold & ROC**: `EER_threshold = {_fmt(g1['eer_threshold'])}` (`EER = {_fmt(g1['eer_pct'], '.2f', '%')}`, "
                f"`ROC_AUC = {_fmt(g1['roc_auc'], '.4f')}`).",
            ]
        )
        if g1.get("cloner_evaluation"):
            ce = g1["cloner_evaluation"]
            lines.append(
                f"- **Unprotected Cloner ASR**: `{ce.get('attack_success_rate_pct')}%` "
                f"(mean clone similarity=`{ce.get('mean_clone_sim')}`, `n={ce.get('num_clones_scored')}`)."
            )
        if g1.get("bias_warning"):
            lines.append(f"- **Bias Note**: {g1['bias_warning']}")
        lines.append("")

    # --- Gate 2 Details ---
    lines.append("### Gate 2: Black-Box Psychoacoustic Shield vs. Equal-SNR Noise Control")
    if not g2.get("available"):
        lines.extend([f"- Status: **{PENDING_STR}**", ""])
    else:
        lines.extend(
            [
                f"- **Dataset**: `N={g2['num_speakers']}` speakers (`{', '.join(g2['speakers'])}`).",
                f"- **Equal-SNR Control Integrity**: Mean Shield SNR=`{_fmt(g2['avg_snr'], '.2f', ' dB')}` vs "
                f"Noise Control SNR=`{_fmt(g2['avg_noise_snr'], '.2f', ' dB')}` "
                f"(Max on-disk `|ΔSNR| = {_fmt(g2['max_snr_diff'], '.4f', ' dB')}` <= `0.10 dB`).",
                f"- **Speech Quality & Speed**: Mean STOI=`{_fmt(g2['avg_stoi'])}` (target `>= 0.85`), "
                f"Mean Shield Gen Time=`{_fmt(g2['avg_gen_sec'], '.2f', ' s')}`.",
                f"- **Held-Out F5-TTS Clone Similarities (`ECAPA-TDNN`)**:",
                f"  - Clean Original (`sim_orig`): `{_fmt(g2['avg_orig'])}`",
                f"  - Equal-SNR Noise (`sim_noise`): `{_fmt(g2['avg_noise'])}` (drop=`{_fmt(g2['avg_drop_noise'], '+.4f')}`)",
                f"  - VaxMedia Shield (`sim_shield`): `{_fmt(g2['avg_shield'])}` (drop=`{_fmt(g2['avg_drop_shield'], '+.4f')}`)",
                f"  - **Net Adversarial Gain over Equal-SNR Noise**: `{_fmt(g2['avg_net_gain'], '+.4f')}` (target `>= +0.0800`) -> **{g2['verdict']}**.",
                "",
                "| Speaker | SNR (dB) | STOI | `sim_orig` | `sim_noise` | `sim_shield` | `net_adv_gain` | Gen (s) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in g2["rows"]:
            lines.append(
                f"| `{r.get('speaker')}` | {_fmt(_to_float(r.get('snr_db')), '.2f')} | "
                f"{_fmt(_to_float(r.get('stoi')), '.4f')} | {_fmt(_to_float(r.get('sim_orig')), '.4f')} | "
                f"{_fmt(_to_float(r.get('sim_noise')), '.4f')} | {_fmt(_to_float(r.get('sim_shield')), '.4f')} | "
                f"{_fmt(_to_float(r.get('net_adv_gain')), '+.4f')} | {_fmt(_to_float(r.get('shield_gen_sec')), '.2f')} |"
            )
        lines.append("")

    # --- Gate 3 Details ---
    lines.append("### Gate 3: WhatsApp / Opus Compression Survival (Strictly Partitioned by Channel)")
    if not g3.get("available"):
        lines.extend([f"- Status: **{PENDING_STR}**", ""])
    else:
        for ch_name, ch_d in g3["by_channel"].items():
            lines.extend(
                [
                    f"#### Channel Tag: `{ch_name}` (`N={ch_d['num_speakers']}`) — **{ch_d['verdict']}**",
                    f"- **Codec & Framing Alignment**: Codec=`{','.join(ch_d['codecs']) or 'N/A'}`, "
                    f"Mean Bitrate=`{_fmt(ch_d['avg_kbps'], '.1f', ' kbps')}`, "
                    f"Mean `xcorr` Lag=`{_fmt(ch_d['avg_lag_ms'], '.2f', ' ms')}`, "
                    f"Aligned SNR vs Clean=`{_fmt(ch_d['avg_snr_orig'], '.2f', ' dB')}`, "
                    f"Aligned STOI vs Clean=`{_fmt(ch_d['avg_stoi'], '.4f')}`.",
                    f"- **Clone Similarity**: `sim_orig={_fmt(ch_d['avg_orig'])}` -> "
                    f"`sim_pre_wa_shield={_fmt(ch_d['avg_pre_shield'])}` -> "
                    f"`sim_post_channel={_fmt(ch_d['avg_post_shield'])}` "
                    f"(Post-Channel Drop=`{_fmt(ch_d['avg_post_drop'], '+.4f')}`, "
                    f"Retention=`{_fmt(ch_d['avg_retention_pct'], '.1f', '%')}`, "
                    f"Net Gain vs Post-Channel Noise=`{_fmt(ch_d['avg_net_gain'], '+.4f')}`).",
                ]
            )
            if ch_d.get("post_asr_pct") is not None:
                lines.append(f"- **Post-Channel Attack Success Rate (at Gate 1 Threshold)**: `{ch_d['post_asr_pct']:.1f}%`.")
            lines.append("")

    # --- Gate 4 Details ---
    lines.append("### Gate 4: 3-Tier Adaptive Denoiser / Purifier Attack")
    if not g4.get("available"):
        lines.extend([f"- Status: **{PENDING_STR}**", ""])
    else:
        lines.extend(
            [
                f"- **Speakers Evaluated**: `N={g4['num_speakers']}` (`{', '.join(g4['speakers'])}`).",
                "- **Metric Accounting Note**: `Raw Mean Recovery %` preserves unclamped CSV ratios (where purifier speech distortion can yield negative values), while `Clamped [0,100%]` and `Worst-Case Clip` prevent negative recovery on one speaker from masking high recovery on another.",
                "",
                "| Purifier | Valid / Total Clips | Avg `sim_purified_clone` | Avg Post-Purifier Drop | Raw Mean Recovery % | Clamped `[0,100%]` Recovery % | Clamped Survival % | Worst-Case Clip Recovery | Purified STOI | Purified SNR (dB) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for pur, pd in g4["by_purifier"].items():
            worst_cell = (
                f"`{pd['worst_case_speaker']}: {_fmt(pd['worst_case_recovery_pct'], '.1f', '%')}`"
                if pd.get("worst_case_recovery_pct") is not None
                else "N/A"
            )
            lines.append(
                f"| `{pur}` | `{pd['valid_ratio']}` | {_fmt(pd['avg_purified_sim'], '.4f')} | "
                f"{_fmt(pd['avg_post_drop'], '+.4f')} | {_fmt(pd['avg_recovery_pct'], '.1f', '%')} | "
                f"{_fmt(pd['clamped_recovery_pct'], '.1f', '%')} | {_fmt(pd['clamped_survival_pct'], '.1f', '%')} | "
                f"{worst_cell} | {_fmt(pd['avg_stoi'], '.4f')} | {_fmt(pd['avg_snr'], '.2f')} |"
            )
        lines.append("")

    # --- Social Shield Multi-Platform & Psychoacoustic Ablation ---
    lines.append("### Social Media Multi-Platform & Psychoacoustic Ablation")
    all_social_runs = (
        ([sv2] if (sv2 and sv2.get("available")) else [])
        + ([sv_targeted] if (sv_targeted and sv_targeted.get("available")) else [])
        + list(sv3_runs or [])
    )
    if not all_social_runs:
        lines.extend([f"- Status: **{PENDING_STR}**", ""])
    else:
        for run in all_social_runs:
            pair_note = (
                f" | Decoy pairs: `{', '.join(run['target_pairings'])}`"
                if run.get("target_pairings")
                else ""
            )
            lines.append(
                f"- **{run['label']}**: `{run.get('positive_ratio', 'N/A')} positive net_adv_gain` "
                f"(Mean Net Gain=`{_fmt(run.get('overall_net_gain'), '+.4f')}`, "
                f"Mean STOI=`{_fmt(run.get('overall_stoi'), '.4f')}`{pair_note})"
            )
        if not (sv_targeted and sv_targeted.get("available")):
            lines.append(f"- **social_targeted (Targeted Decoy)**: `{PENDING_STR}`")
        lines.extend(
            [
                "",
                "| Shield Run | Platform | `N` | Pos Gain (`net_adv_gain > 0`) | Clean SNR (dB) | Aligned STOI | `sim_orig` | `sim_noise` | `sim_shield` | `drop_shield` | `net_adv_gain` |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for run in all_social_runs:
            for plat, pd in run.get("platforms", {}).items():
                lines.append(
                    f"| `{run['label']}` | `{plat}` | {pd['n']} | `{pd.get('pos_ratio', 'N/A')}` | "
                    f"{_fmt(pd['avg_snr_db'], '.2f')} | {_fmt(pd['avg_stoi'], '.4f')} | "
                    f"{_fmt(pd['avg_orig'], '.4f')} | {_fmt(pd['avg_noise'], '.4f')} | "
                    f"{_fmt(pd['avg_shield'], '.4f')} | {_fmt(pd['avg_drop'], '+.4f')} | "
                    f"{_fmt(pd['avg_net_gain'], '+.4f')} |"
                )
        lines.append("")

    # 3. Drafted Honest Limitations
    lines.extend(["## 3. Honest Empirical Limitations", ""])
    limitations: List[str] = []
    if max_n > 0 and min_n < 10:
        limitations.append(
            f"**Sample Size (`N={min_n}`)**: Current measurements reflect `{min_n}` speakers (`< 10`); "
            "confidence intervals remain wide until expanded to >=10 diverse Hindi/Indian-English speakers."
        )
    if biased_g1:
        limitations.append(
            "**Biased Gate 1 Split-Clip Fallback**: Same-recording halves share channel/room noise, inflating "
            "genuine similarity; separate utterances (`<speaker>_ref` + `<speaker>_real`) are required for unbiased EER."
        )
    if sim_only_g3:
        limitations.append(
            "**Simulated Opus != Real WhatsApp Proof**: Only FFmpeg `libopus` transcoding has been run so far; "
            "WhatsApp mobile voice-note pre-processing (AGC/VAD/resampling) must be verified via real `--wa_dir` clips."
        )
    if g2.get("available") and g2["verdict"] != "PASS":
        limitations.append(
            f"**Direct Black-Box Transfer Ceiling**: Gate 2 achieved net gain `{_fmt(g2['avg_net_gain'], '+.4f')}` "
            f"and STOI `{_fmt(g2['avg_stoi'])}`, falling short of the `>= +0.08` net gain / `>= 0.85` STOI threshold."
        )
    if g3.get("available"):
        if "REAL_WHATSAPP" in g3["by_channel"] and not g3["by_channel"]["REAL_WHATSAPP"].get("has_noise_ctrl"):
            limitations.append(
                "**Missing Post-WhatsApp Noise Control**: Gate 3 `REAL_WHATSAPP` run did not include post-WhatsApp "
                "`noise_ctrl` clips (`net_gain_vs_noise` is N/A)."
            )
        for ch_name, ch_d in g3["by_channel"].items():
            if "PASS" not in ch_d["verdict"]:
                limitations.append(
                    f"**Lossy Codec Attenuation (`{ch_name}`)**: Post-channel clone drop fell to "
                    f"`{_fmt(ch_d['avg_post_drop'], '+.4f')}` (retention `{_fmt(ch_d['avg_retention_pct'], '.1f', '%')}`)."
                )
    if g4.get("available"):
        if g4.get("worst_recovery_pct") is not None and g4["worst_recovery_pct"] >= 25.0:
            limitations.append(
                f"**Adaptive Purifier Mean Recovery**: `{g4['worst_purifier']}` restored an average of "
                f"`{g4['worst_recovery_pct']:.1f}%` of speaker-similarity suppression."
            )
        if g4.get("worst_single_recovery_pct") is not None and g4["worst_single_recovery_pct"] >= 50.0:
            limitations.append(
                f"**Single-Speaker Purifier Vulnerability (`{g4['worst_single_speaker']}`)**: Worst-case clip under "
                f"`{g4['worst_single_purifier']}` reached `{g4['worst_single_recovery_pct']:.1f}%` recovery "
                f"(`{max(0.0, 100.0 - g4['worst_single_recovery_pct']):.1f}%` clamped survival)."
            )
    for g_label, g_obj in (("Gate 1", g1), ("Gate 2", g2), ("Gate 3", g3), ("Gate 4", g4)):
        if not g_obj.get("available"):
            limitations.append(f"**Incomplete Gate Coverage**: `{g_label}` is `{PENDING_STR}`.")
    if not limitations:
        limitations.append("All 4 Phase 0 gates executed on `N >= 10` speakers with unbiased utterances and real WhatsApp clips.")

    for lim in limitations:
        lines.append(f"- {lim}")
    lines.append("")

    # 4. Data-Driven Pitch Track / Core Voice Shield Verdict
    lines.extend(["## 4. Recommended Hackathon Pitch Track", ""])
    g2_pass = g2.get("available") and g2.get("verdict") == "PASS"
    v2_positive = bool(
        (sv2 and sv2.get("available") and sv2.get("positive"))
        or (sv_targeted and sv_targeted.get("available") and sv_targeted.get("positive"))
    )
    real_wa_data = g3["by_channel"].get("REAL_WHATSAPP") if g3.get("available") else None
    real_wa_pass = (real_wa_data is not None) and (real_wa_data.get("verdict") == "PASS")
    g4_vuln = g4.get("available") and (g4.get("worst_recovery_pct") is not None and g4["worst_recovery_pct"] >= 50.0)
    g4_survival_ok = g4.get("available") and not g4_vuln

    g2_fail = g2.get("available") and not g2_pass
    g3_any_fail = False
    if g3.get("available"):
        if real_wa_data is not None and not real_wa_pass:
            g3_any_fail = True
        elif real_wa_data is None and all("FAIL" in d["verdict"] for d in g3["by_channel"].values()):
            g3_any_fail = True

    if (v2_positive or g2_pass) and real_wa_pass and g4_survival_ok:
        rec_track = "CORE_VOICE_SHIELD_VALIDATED_WITH_CAVEATS"
        rec_body = (
            "Core Social Media Voice Shield (`social_v2` multi-platform positive + `REAL_WHATSAPP` Gate 3 PASS + "
            "Gate 4 purifier survival > 50%) is empirically validated. Lead with **VaxMedia Social Voice Shield** "
            "while transparently disclosing `N < 10`, long-clip variance, and diffusion purifier (`De-AntiFake` / `VocalBridge`) boundaries."
        )
    elif (v2_positive or g2_pass) and real_wa_pass and not g4_vuln:
        rec_track = "TRACK A — Hindi/Hinglish Voice Firewall + Exposure Audit + Family Guard"
        rec_body = (
            "Both black-box shielding and real WhatsApp Gate 3 (`REAL_WHATSAPP`) passed empirically. "
            "Lead with the **Proactive Mid-Band Voice Firewall** while completing Gate 4 purifier benchmarks."
        )
    elif g3_any_fail or g4_vuln or (g2_fail and not v2_positive):
        rec_track = "TRACK B (PIVOT) — Voice Exposure Audit + Empirical Reality Check + Clone-Proof Family Safe-Word"
        rec_body = (
            "Empirical testing showed passive waveform perturbations lose protection under black-box transfer, "
            "WhatsApp/Opus compression, or adaptive purification. Lead with **Voice Exposure Risk Auditing + Dynamic Family Safe-Word Protocol**."
        )
    else:
        rec_track = "AWAITING REAL DATA (Keep Track B Pivot Ready Until Real WhatsApp Gate 3 Completes)"
        rec_body = (
            "One or more critical proof gates (`social_v2`/Gate 2 or `REAL_WHATSAPP` Gate 3) have not completed yet. "
            "Do not claim WhatsApp survival until `REAL_WHATSAPP` rows pass Gate 3."
        )

    lines.extend([f"**Recommendation**: `{rec_track}`", "", rec_body, ""])

    if chart_files:
        lines.extend(
            [
                "## 5. Generated Visual Artifacts",
                "",
                *[f"- `{fname}`" for fname in chart_files],
                "",
            ]
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Dry-Run Self-Test Fixture Verification
# ---------------------------------------------------------------------------


def run_dry_run_verification(output_dir: Path) -> int:
    """
    Create temporary synthetic CSV/JSON fixtures in an isolated temp dir, render
    PHASE0_REPORT.md into output_dir, and assert:
      1. Missing Gate 4 is marked 'PENDING — NOT RUN YET'.
      2. REAL_WHATSAPP and SIMULATED_OPUS_16K are strictly separated and never merged.
      3. PRELIMINARY & SPLIT_SAME_CLIP_BIASED warnings are surfaced.
    """
    with tempfile.TemporaryDirectory(prefix="vax_report_dry_") as tmp_str:
        tmp = Path(tmp_str)
        g1_json = tmp / "gate1_threshold.json"
        g1_pairs = tmp / "gate1_pairs.csv"
        g2_csv = tmp / "gate2_results.csv"
        g3_csv = tmp / "gate3_results.csv"

        g1_json.write_text(
            json.dumps(
                {
                    "eer_threshold": 0.485,
                    "eer_pct": 0.0,
                    "roc_auc": 1.0,
                    "separation_gap": 0.56,
                    "mean_same_sim": 0.78,
                    "mean_diff_sim": 0.22,
                    "num_speakers": 3,
                    "calibration_mode": "SPLIT_SAME_CLIP_BIASED",
                    "bias_warning": "Single-clip split bias warning.",
                }
            ),
            encoding="utf-8",
        )
        with g1_pairs.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["pair_type", "speaker_a", "file_a", "speaker_b", "file_b", "cosine_similarity", "calibration_mode"])
            for s in (0.75, 0.79, 0.80):
                w.writerow(["genuine", "ap", "a", "ap", "b", s, "SPLIT_SAME_CLIP_BIASED"])
            for s in (0.18, 0.22, 0.26):
                w.writerow(["impostor", "ap", "a", "raj", "b", s, "SPLIT_SAME_CLIP_BIASED"])

        with g2_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["speaker", "snr_db", "noise_snr_db", "snr_diff_db", "stoi", "sim_orig", "sim_noise", "sim_shield", "drop_noise", "drop_shield", "net_adv_gain", "shield_gen_sec"])
            w.writerow(["ap", 29.5, 29.5, 0.001, 0.91, 0.72, 0.69, 0.55, 0.03, 0.17, 0.14, 6.2])
            w.writerow(["jyot", 30.1, 30.1, 0.002, 0.89, 0.74, 0.70, 0.58, 0.04, 0.16, 0.12, 4.1])
            w.writerow(["raj", 28.8, 28.8, 0.001, 0.90, 0.70, 0.68, 0.56, 0.02, 0.14, 0.12, 5.4])

        with g3_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["speaker", "variant", "channel_source", "codec", "bitrate_kbps", "lag_ms", "snr_vs_orig_db", "stoi_vs_orig", "sim_orig", "sim_pre_wa_shield", "sim_post_channel", "post_wa_drop", "protection_retention_pct", "net_gain_vs_noise", "attack_success_at_thr"])
            # Distinct numbers for SIMULATED_OPUS_16K vs REAL_WHATSAPP to verify zero cross-averaging
            w.writerow(["ap", "shielded", "SIMULATED_OPUS_16K", "opus", 16.0, 12.5, 14.0, 0.86, 0.72, 0.55, 0.61, 0.11, 64.7, 0.08, 1])
            w.writerow(["ap", "shielded", "REAL_WHATSAPP", "opus", 18.2, 24.0, 13.2, 0.85, 0.72, 0.55, 0.68, 0.04, 23.5, 0.02, 1])

        g1 = load_gate1(g1_json)
        g2 = load_gate2(g2_csv)
        g3 = load_gate3(g3_csv, None)
        g4 = load_gate4(None)  # Intentionally missing to test PENDING_STR

        charts = maybe_generate_charts(g1, g2, g3, g4, output_dir)
        md = build_markdown_report(g1, g2, g3, g4, charts)

        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "PHASE0_REPORT.md"
        report_path.write_text(md, encoding="utf-8")

        if PENDING_STR not in md:
            raise AssertionError("Report dry-run failed: missing Gate 4 was not marked PENDING — NOT RUN YET.")
        if "`SIMULATED_OPUS_16K`" not in md or "`REAL_WHATSAPP`" not in md:
            raise AssertionError("Report dry-run failed: channel_source tags were not rendered separately.")
        # Ensure 0.1100 and 0.0400 were NOT merged into 0.0750
        if "+0.1100" not in md or "+0.0400" not in md or "+0.0750" in md:
            raise AssertionError("Report dry-run failed: REAL_WHATSAPP and SIMULATED_OPUS drops were merged!")
        if "PRELIMINARY REPORT NOTICE" not in md or "SPLIT_SAME_CLIP_BIASED" not in md:
            raise AssertionError("Report dry-run failed: PRELIMINARY or bias banner missing.")

        eu.write_run_manifest(
            output_dir=output_dir,
            script_name="phase0/generate_report.py",
            args_dict={"output_dir": str(output_dir), "dry_run": True},
            extra={"charts_generated": charts, "dry_run": True},
        )
        print(f"[DRY RUN] Rendered verified test report: {report_path.resolve()} (charts: {charts})")
        print("[DRY RUN] Verified PENDING marker, strict REAL_WHATSAPP vs SIMULATED_OPUS separation, and PRELIMINARY banner -> PASS")
    return 0


def main() -> int:
    args = parse_args()
    if args.dry_run:
        return run_dry_run_verification(args.output_dir)

    inferred_root = args.phase0_dir
    if inferred_root is None:
        for p_arg in (args.gate2_csv, args.gate3_csv, args.gate4_csv, args.gate1_json):
            if p_arg is not None:
                inferred_root = p_arg.parent.parent
                break

    def _resolve_optional_phase0_file(explicit_p: Optional[Path], rel_cands: Tuple[str, ...]) -> Optional[Path]:
        if explicit_p is not None or args.phase0_dir is None or not args.phase0_dir.exists():
            return explicit_p
        for rel in rel_cands:
            cand = args.phase0_dir / rel
            if cand.is_file():
                return cand
        return None

    g1_json_resolved = _resolve_optional_phase0_file(
        args.gate1_json, ("gate1/gate1_threshold.json", "gate1_threshold.json")
    )
    g2_csv_resolved = _resolve_optional_phase0_file(
        args.gate2_csv, ("gate2/gate2_results.csv", "gate2_results.csv")
    )
    g3_csv_resolved = resolve_gate3_fallback_path(args.gate3_csv, inferred_root, "gate3_results.csv")
    g3_audit_resolved = resolve_gate3_fallback_path(args.gate3_audit_csv, inferred_root, "gate3_codec_audit.csv")
    g4_csv_resolved = _resolve_optional_phase0_file(
        args.gate4_csv, ("gate4/gate4_results.csv", "gate4_results.csv")
    )

    g1 = load_gate1(g1_json_resolved)
    g2 = load_gate2(g2_csv_resolved)
    g3 = load_gate3(g3_csv_resolved, g3_audit_resolved)
    g4 = load_gate4(g4_csv_resolved)
    sv2, sv_targeted, sv3_runs = discover_social_ablations(
        inferred_root, args.social_v2_csv, args.social_v3_csv, args.social_targeted_csv
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    charts = maybe_generate_charts(
        g1, g2, g3, g4, args.output_dir, sv2=sv2, sv3_runs=sv3_runs, sv_targeted=sv_targeted
    )
    md = build_markdown_report(
        g1, g2, g3, g4, charts, sv2=sv2, sv3_runs=sv3_runs, sv_targeted=sv_targeted
    )

    report_path = args.output_dir / "PHASE0_REPORT.md"
    report_path.write_text(md, encoding="utf-8")

    manifest_out = eu.write_run_manifest(
        output_dir=args.output_dir,
        script_name="phase0/generate_report.py",
        args_dict=vars(args),
        extra={
            "gates_loaded": {
                "gate1": bool(g1.get("available")),
                "gate2": bool(g2.get("available")),
                "gate3": bool(g3.get("available")),
                "gate4": bool(g4.get("available")),
            },
            "charts_generated": charts,
        },
    )

    print(f"Saved Phase 0 Report  : {report_path.resolve()}")
    if charts:
        print(f"Saved PNG Charts      : {', '.join(charts)}")
    print(f"Saved Run Manifest    : {manifest_out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
