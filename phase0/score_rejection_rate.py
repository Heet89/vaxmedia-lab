#!/usr/bin/env python3
"""
Phase 0 — Clone Accept / Reject Rate Scorer (`phase0/score_rejection_rate.py`).

Pure Python stdlib utility that converts continuous held-out ECAPA-TDNN cosine similarities
across Phase 0 benchmark CSVs (`social_v2`, `social_targeted`, single-run `gate3_eval`/`gate3`,
real platform uploads in `social_yt_eval/` / `social_ig_eval/` / `social_*_eval/` / `social_upload/`,
all `*ablation*/ablation_results.csv` grouped by `config_tag`, and `cloner2_xtts`) into binary
verifier decisions (`ACCEPT >= thr` vs. `REJECT < thr`) using the calibrated EER threshold from
`phase0/gate1_calibrate.py` (`gate1_threshold.json`).

Strict Honesty Invariants (`AGENTS.md`):
  - Pure Python stdlib only (zero new pip packages).
  - Never invents or hardcodes a fallback EER threshold: if `gate1_threshold.json` is missing
    or uncalibrated (`eer_threshold` is null / dry-run), writes an explicit `PENDING` report.
  - Uses deterministic single-run Gate 3 selection (`REAL_WHATSAPP` > `SIMULATED_OPUS`,
    `has_noise_ctrl` > newest `mtime`) matching `generate_report.py` so rows from separate
    `gate3*/` runs are never mixed.
"""

from __future__ import annotations

import os

# Mandatory headless Matplotlib guard BEFORE any other imports
os.environ["MPLBACKEND"] = "Agg"

import argparse
import csv
import json
import math
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute Clone Accept/Reject Rate (%%) across Phase 0 CSVs at a calibrated Gate 1 EER threshold."
    )
    parser.add_argument(
        "--phase0_dir",
        type=Path,
        default=Path("outputs"),
        help="Root Phase 0 outputs directory containing gate1*/, social_v2/, social_targeted/, gate3_eval/, social_*_eval/, *ablation*/.",
    )
    parser.add_argument(
        "--threshold_json",
        type=Path,
        default=None,
        help="Optional explicit path to gate1_threshold.json (default: auto-search <phase0_dir>/**/gate1_threshold.json).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Directory to write rejection_rate_summary.md and rejection_rate_summary.json (default: <phase0_dir>/rejection_audit).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Verify PENDING behavior, social_yt_eval/social_ig_eval upload discovery, ablation config_tag grouping, and EER %% math.",
    )
    return parser.parse_args()


def _to_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.upper().startswith("N/A") or s.upper() == "PENDING":
        return None
    try:
        f = float(s)
        return None if math.isnan(f) else f
    except ValueError:
        return None


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val:.1f}%"


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def discover_threshold_json(
    phase0_dir: Path, explicit_json: Optional[Path]
) -> Tuple[Optional[Path], Optional[Dict[str, Any]], str]:
    """
    Locate and validate `gate1_threshold.json` matching `phase0/gate1_calibrate.py`'s exact schema.
    Prefers `SEPARATE_UTTERANCE (UNBIASED)` > largest `num_speakers` > newest `mtime`.
    Returns `(chosen_path, payload, status_reason)`.
    """
    candidates: List[Path] = []
    if explicit_json is not None:
        if not explicit_json.is_file():
            return None, None, f"Explicit --threshold_json not found: {explicit_json}"
        candidates.append(explicit_json)
    elif phase0_dir.exists():
        seen: set[Path] = set()
        direct = phase0_dir / "gate1_threshold.json"
        if direct.is_file():
            candidates.append(direct)
            seen.add(direct.resolve())
        for sub in sorted(phase0_dir.glob("gate1*")):
            if sub.is_dir():
                cand = sub / "gate1_threshold.json"
                if cand.is_file() and cand.resolve() not in seen:
                    candidates.append(cand)
                    seen.add(cand.resolve())
        for extra in sorted(phase0_dir.rglob("gate1_threshold.json")):
            if extra.resolve() not in seen:
                candidates.append(extra)
                seen.add(extra.resolve())

    if not candidates:
        return (
            None,
            None,
            "PENDING — No gate1_threshold.json found (run phase0/gate1_calibrate.py on multi-utterance speaker pairs).",
        )

    valid_ranked: List[Tuple[int, int, float, Path, Dict[str, Any]]] = []
    for cand in candidates:
        try:
            raw = json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            continue
        thr = _to_float(raw.get("eer_threshold"))
        if thr is None or raw.get("status") == "DRY_RUN_NO_MODEL_SCORES":
            continue
        mode = str(raw.get("calibration_mode", ""))
        is_unbiased = 1 if "UNBIASED" in mode.upper() else 0
        n_spk = int(raw.get("num_speakers") or 0)
        valid_ranked.append((is_unbiased, n_spk, os.path.getmtime(cand), cand, raw))

    if not valid_ranked:
        return (
            candidates[0],
            None,
            "PENDING — gate1_threshold.json contains no calibrated numeric eer_threshold (dry-run placeholder only).",
        )

    valid_ranked.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    _, _, _, best_p, best_payload = valid_ranked[0]
    return best_p, best_payload, "CALIBRATED"


def select_single_gate3_csv(phase0_dir: Path) -> Optional[Path]:
    """
    Single-run Gate 3 selector matching `phase0/generate_report.py`:
      1. REAL_WHATSAPP rows > SIMULATED_OPUS_* rows
      2. has_noise_ctrl (`variant == 'noise_ctrl'` or valid `net_gain_vs_noise`) > without noise_ctrl
      3. Newest file modification time (`os.path.getmtime`)
    Never mixes rows across distinct `gate3*/` folders.
    """
    if not phase0_dir.exists():
        return None
    real_cands = [
        phase0_dir / "gate3_eval" / "gate3_results.csv",
        phase0_dir / "gate3" / "gate3_results.csv",
        phase0_dir / "gate3_results.csv",
    ]
    sim_cand = phase0_dir / "gate3_sim" / "gate3_results.csv"

    scored_real: List[Tuple[int, int, float, Path]] = []
    scored_other: List[Tuple[int, float, Path]] = []

    for cand in real_cands:
        if not cand.is_file():
            continue
        rows = [r for r in _read_csv(cand) if _to_float(r.get("sim_post_channel")) is not None]
        if not rows:
            continue
        real_rows = [r for r in rows if str(r.get("channel_source") or "").strip().upper() == "REAL_WHATSAPP"]
        t_rows = real_rows if real_rows else rows
        has_noise = any(
            str(r.get("variant") or "").strip().lower() == "noise_ctrl"
            or _to_float(r.get("net_gain_vs_noise")) is not None
            for r in t_rows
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
        s_rows = [r for r in _read_csv(sim_cand) if _to_float(r.get("sim_post_channel")) is not None]
        if s_rows:
            has_s_noise = any(
                str(r.get("variant") or "").strip().lower() == "noise_ctrl"
                or _to_float(r.get("net_gain_vs_noise")) is not None
                for r in s_rows
            )
            scored_other.append((1 if has_s_noise else 0, os.path.getmtime(sim_cand), sim_cand))

    if scored_other:
        scored_other.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return scored_other[0][2]
    return None


def _score_triplets(
    records: List[Tuple[Optional[float], Optional[float], Optional[float]]],
    thr: float,
) -> Dict[str, Any]:
    """
    Given list of `(sim_orig, sim_shield, sim_noise_ctrl)` tuples and threshold `thr`:
      - unprotected_accept_rate_pct : % with `sim_orig >= thr`
      - shielded_reject_rate_pct    : % with `sim_shield < thr`
      - noise_ctrl_reject_rate_pct  : % with `sim_noise_ctrl < thr` (None if absent)
    """
    orig_vals = [o for o, _, _ in records if o is not None]
    sh_vals = [s for _, s, _ in records if s is not None]
    ns_vals = [n for _, _, n in records if n is not None]

    orig_acc = (100.0 * sum(1 for v in orig_vals if v >= thr) / len(orig_vals)) if orig_vals else None
    sh_rej = (100.0 * sum(1 for v in sh_vals if v < thr) / len(sh_vals)) if sh_vals else None
    ns_rej = (100.0 * sum(1 for v in ns_vals if v < thr) / len(ns_vals)) if ns_vals else None

    return {
        "n_clips": len(sh_vals) if sh_vals else len(records),
        "n_orig_scored": len(orig_vals),
        "n_noise_scored": len(ns_vals),
        "unprotected_accept_rate_pct": round(orig_acc, 2) if orig_acc is not None else None,
        "shielded_reject_rate_pct": round(sh_rej, 2) if sh_rej is not None else None,
        "noise_ctrl_reject_rate_pct": round(ns_rej, 2) if ns_rej is not None else None,
    }


def _score_social_rows(
    rows: List[Dict[str, str]],
    suite_name: str,
    csv_path_str: str,
    thr: float,
) -> Optional[Dict[str, Any]]:
    scored_rows = [r for r in rows if _to_float(r.get("sim_shield")) is not None]
    if not scored_rows:
        return None
    by_plat: Dict[str, List[Tuple[Optional[float], Optional[float], Optional[float]]]] = {}
    all_recs: List[Tuple[Optional[float], Optional[float], Optional[float]]] = []
    for r in scored_rows:
        plat = str(r.get("platform") or "Clean").strip() or "Clean"
        ns_val = _to_float(r.get("sim_noise_ctrl"))
        if ns_val is None:
            ns_val = _to_float(r.get("sim_noise"))
        trip = (
            _to_float(r.get("sim_orig")),
            _to_float(r.get("sim_shield")),
            ns_val,
        )
        by_plat.setdefault(plat, []).append(trip)
        all_recs.append(trip)

    return {
        "suite": suite_name,
        "csv_path": csv_path_str,
        "overall": _score_triplets(all_recs, thr),
        "by_platform": {plat: _score_triplets(trips, thr) for plat, trips in by_plat.items()},
    }


def score_social_csv(csv_path: Path, suite_name: str, thr: float) -> Optional[Dict[str, Any]]:
    """Score `social_v2_results.csv`, `social_targeted_results.csv`, or `cloner2_xtts_results.csv`."""
    return _score_social_rows(_read_csv(csv_path), suite_name=suite_name, csv_path_str=str(csv_path), thr=thr)


def discover_and_score_ablation_csvs(phase0_dir: Path, thr: float) -> Dict[str, Dict[str, Any]]:
    """
    Auto-discover all ablation CSVs (`ablation_results.csv`, `ablation/ablation_results.csv`,
    `*ablation*/ablation_results.csv`, or `*ablation*/*results.csv`) and group rows by `config_tag`
    so every ablation configuration's EER rejection % is visible side-by-side.
    """
    if not phase0_dir.exists():
        return {}

    seen_files: set[Path] = set()
    ablation_csvs: List[Path] = []
    priority_rels = ("ablation/ablation_results.csv", "ablation_results.csv")
    for rel in priority_rels:
        p = phase0_dir / rel
        if p.is_file():
            seen_files.add(p.resolve())
            ablation_csvs.append(p)

    for p in sorted(phase0_dir.rglob("*.csv")):
        rp = p.resolve()
        if rp in seen_files:
            continue
        parts_low = [pt.lower() for pt in p.parts]
        if "rejection_audit" in parts_low or "final_audit" in parts_low:
            continue
        is_ab = (
            p.name.lower() == "ablation_results.csv"
            or (any("ablation" in pt for pt in parts_low) and p.name.lower().endswith("results.csv"))
        )
        if is_ab:
            seen_files.add(rp)
            ablation_csvs.append(p)

    grouped_by_cfg: Dict[str, Tuple[str, List[Dict[str, str]]]] = {}
    for csv_p in ablation_csvs:
        rows = [r for r in _read_csv(csv_p) if _to_float(r.get("sim_shield")) is not None]
        if not rows:
            continue
        folder_name = csv_p.parent.name if csv_p.parent.resolve() != phase0_dir.resolve() else "root"
        local_groups: Dict[str, List[Dict[str, str]]] = {}
        for r in rows:
            cfg = str(r.get("config_tag") or folder_name).strip() or folder_name
            local_groups.setdefault(cfg, []).append(r)

        for cfg, c_rows in local_groups.items():
            key_label = cfg
            if key_label in grouped_by_cfg and grouped_by_cfg[key_label][0] != str(csv_p):
                key_label = f"{cfg} ({folder_name})"
            grouped_by_cfg[key_label] = (str(csv_p), c_rows)

    scored_ablations: Dict[str, Dict[str, Any]] = {}
    for cfg_label, (src_str, c_rows) in grouped_by_cfg.items():
        suite_id = f"ablation:{cfg_label}"
        sc = _score_social_rows(c_rows, suite_name=suite_id, csv_path_str=src_str, thr=thr)
        if sc is not None:
            sc["config_tag"] = cfg_label
            scored_ablations[cfg_label] = sc
    return scored_ablations


def score_gate3_csv(csv_path: Path, thr: float) -> Optional[Dict[str, Any]]:
    """
    Score `gate3_results.csv` written by `phase0/gate3_whatsapp_eval.py`.
    Pairs `variant == 'shielded'` rows with `variant == 'noise_ctrl'` rows by `(speaker, channel_source)`.
    """
    rows = [r for r in _read_csv(csv_path) if _to_float(r.get("sim_post_channel")) is not None]
    if not rows:
        return None

    noise_lookup: Dict[Tuple[str, str], float] = {}
    for r in rows:
        var_raw = str(r.get("variant") or "shielded").strip().lower()
        if var_raw == "noise_ctrl":
            spk = str(r.get("speaker") or "").strip().lower()
            ch = str(r.get("channel_source") or "UNKNOWN").strip() or "UNKNOWN"
            sc = _to_float(r.get("sim_post_channel"))
            if spk and sc is not None:
                noise_lookup[(spk, ch)] = sc

    by_ch: Dict[str, List[Tuple[Optional[float], Optional[float], Optional[float]]]] = {}
    all_recs: List[Tuple[Optional[float], Optional[float], Optional[float]]] = []
    for r in rows:
        var_raw = str(r.get("variant") or "shielded").strip().lower()
        if var_raw != "shielded":
            continue
        spk = str(r.get("speaker") or "").strip().lower()
        ch = str(r.get("channel_source") or "UNKNOWN").strip() or "UNKNOWN"
        sh_post = _to_float(r.get("sim_post_channel"))
        ns_post = noise_lookup.get((spk, ch))
        if ns_post is None and sh_post is not None:
            ng = _to_float(r.get("net_gain_vs_noise"))
            if ng is not None:
                ns_post = sh_post + ng
        trip = (
            _to_float(r.get("sim_orig")),
            sh_post,
            ns_post,
        )
        by_ch.setdefault(ch, []).append(trip)
        all_recs.append(trip)

    if not all_recs:
        return None

    return {
        "suite": "gate3_whatsapp",
        "csv_path": str(csv_path),
        "overall": _score_triplets(all_recs, thr),
        "by_platform": {ch: _score_triplets(trips, thr) for ch, trips in sorted(by_ch.items())},
    }


def discover_social_upload_csvs(phase0_dir: Path) -> List[Path]:
    """
    Auto-discover all `social_upload_results.csv` files across `social_upload/`,
    `social_yt_eval/`, `social_ig_eval/`, any `social_*_eval/`, or root `phase0_dir`.
    """
    if not phase0_dir.exists():
        return []

    seen: set[Path] = set()
    found: List[Path] = []

    priority_rels = (
        "social_upload/social_upload_results.csv",
        "social_yt_eval/social_upload_results.csv",
        "social_ig_eval/social_upload_results.csv",
        "social_upload_results.csv",
    )
    for rel in priority_rels:
        p = phase0_dir / rel
        if p.is_file() and p.resolve() not in seen:
            seen.add(p.resolve())
            found.append(p)

    for sub in sorted(phase0_dir.glob("social_*_eval")):
        if sub.is_dir():
            cand = sub / "social_upload_results.csv"
            if cand.is_file() and cand.resolve() not in seen:
                seen.add(cand.resolve())
                found.append(cand)

    for extra in sorted(phase0_dir.rglob("social_upload_results.csv")):
        rp = extra.resolve()
        parts_low = [pt.lower() for pt in extra.parts]
        if rp not in seen and "rejection_audit" not in parts_low and "final_audit" not in parts_low:
            seen.add(rp)
            found.append(extra)

    return found


def _score_upload_records(rows: List[Dict[str, str]], thr: float) -> Dict[str, Any]:
    trips: List[Tuple[Optional[float], Optional[float], Optional[float]]] = []
    dl_orig_vals: List[float] = []
    pre_sh_vals: List[float] = []

    for r in rows:
        s_orig = _to_float(r.get("sim_orig"))
        s_dl_orig = _to_float(r.get("sim_downloaded_orig"))
        s_pre_sh = _to_float(r.get("sim_protected_pre_upload"))
        s_dl_prot = _to_float(r.get("sim_downloaded_post_platform"))
        if s_dl_prot is None:
            s_dl_prot = _to_float(r.get("sim_downloaded_protected"))

        if s_dl_orig is not None:
            dl_orig_vals.append(s_dl_orig)
        if s_pre_sh is not None:
            pre_sh_vals.append(s_pre_sh)
        trips.append((s_orig, s_dl_prot, None))

    base = _score_triplets(trips, thr)
    base["n_downloaded_orig_scored"] = len(dl_orig_vals)
    base["downloaded_orig_accept_rate_pct"] = (
        round(100.0 * sum(1 for v in dl_orig_vals if v >= thr) / len(dl_orig_vals), 2)
        if dl_orig_vals
        else None
    )
    base["pre_upload_shielded_reject_rate_pct"] = (
        round(100.0 * sum(1 for v in pre_sh_vals if v < thr) / len(pre_sh_vals), 2)
        if pre_sh_vals
        else None
    )
    return base


def score_social_upload_csvs(csv_paths: List[Path], thr: float) -> Optional[Dict[str, Any]]:
    """
    Aggregate and score real social upload rows across `social_yt_eval/`, `social_ig_eval/`,
    `social_*_eval/`, and `social_upload/`, reporting per-platform `unprotected_accept_rate_pct`,
    `downloaded_orig_accept_rate_pct`, and `shielded_reject_rate_pct`.
    """
    dedup_rows: List[Dict[str, str]] = []
    seen_keys: set[Tuple[str, str, str, str]] = set()
    used_paths: List[str] = []

    for csv_p in csv_paths:
        file_rows = [
            r
            for r in _read_csv(csv_p)
            if (
                _to_float(r.get("sim_downloaded_post_platform")) is not None
                or _to_float(r.get("sim_downloaded_protected")) is not None
            )
        ]
        if not file_rows:
            continue
        used_paths.append(str(csv_p))
        for r in file_rows:
            dedup_k = (
                str(r.get("timestamp_utc") or ""),
                str(r.get("speaker") or ""),
                str(r.get("platform") or ""),
                str(r.get("downloaded_file") or csv_p.as_posix()),
            )
            if dedup_k in seen_keys and dedup_k[0] != "":
                continue
            seen_keys.add(dedup_k)
            dedup_rows.append(r)

    if not dedup_rows:
        return None

    by_plat_rows: Dict[str, List[Dict[str, str]]] = {}
    for r in dedup_rows:
        plat = str(r.get("platform") or "other").strip().lower() or "other"
        by_plat_rows.setdefault(plat, []).append(r)

    return {
        "suite": "social_upload_real",
        "csv_path": used_paths[0],
        "csv_paths": used_paths,
        "overall": _score_upload_records(dedup_rows, thr),
        "by_platform": {plat: _score_upload_records(p_rows, thr) for plat, p_rows in sorted(by_plat_rows.items())},
    }


def evaluate_rejection_rates(
    phase0_dir: Path,
    threshold_json: Optional[Path],
    output_dir: Path,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    thr_path, thr_payload, status_msg = discover_threshold_json(phase0_dir, threshold_json)
    now_utc = datetime.now(timezone.utc).isoformat()

    if thr_payload is None:
        summary: Dict[str, Any] = {
            "generated_at_utc": now_utc,
            "status": "PENDING",
            "reason": status_msg,
            "phase0_dir": str(phase0_dir),
            "threshold_json": str(thr_path) if thr_path else None,
            "eer_threshold": None,
            "suites": {},
            "ablation_by_config": {},
        }
        md_lines = [
            "# VaxMedia Clone Accept / Reject Rate Audit — PENDING",
            "",
            f"- **Generated (UTC):** {now_utc}",
            f"- **Phase 0 Dir:** `{phase0_dir}`",
            f"- **Status:** `{status_msg}`",
            "",
            "> **Why PENDING?** Clone Accept/Reject Rate (%) requires a calibrated numeric `eer_threshold` from `phase0/gate1_calibrate.py` (ideally on `SEPARATE_UTTERANCE (UNBIASED)` `<speaker>_ref` + `<speaker>_real` pairs). Per `AGENTS.md`, VaxMedia never invents fallback thresholds.",
            "",
        ]
        (output_dir / "rejection_rate_summary.md").write_text("\n".join(md_lines), encoding="utf-8", newline="\n")
        (output_dir / "rejection_rate_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"[Rejection Audit] {status_msg} -> wrote PENDING report to {output_dir.resolve()}")
        return summary

    thr = float(thr_payload["eer_threshold"])
    cal_mode = str(thr_payload.get("calibration_mode", "UNKNOWN"))
    n_cal_spk = int(thr_payload.get("num_speakers", 0))
    bias_warn = thr_payload.get("bias_warning")

    suites: Dict[str, Dict[str, Any]] = {}

    for rel_cands, s_name in (
        (("social_v2/social_v2_results.csv", "social_v2_results.csv"), "social_v2"),
        (("social_targeted/social_targeted_results.csv", "social_targeted_results.csv"), "social_targeted"),
        (("cloner2_xtts/cloner2_xtts_results.csv", "cloner2_xtts_results.csv"), "cloner2_xtts"),
    ):
        found_p: Optional[Path] = None
        for rel in rel_cands:
            cand = phase0_dir / rel
            if cand.is_file():
                found_p = cand
                break
        if found_p is not None:
            scored = score_social_csv(found_p, s_name, thr)
            if scored is not None:
                suites[s_name] = scored

    g3_p = select_single_gate3_csv(phase0_dir)
    if g3_p is not None:
        g3_scored = score_gate3_csv(g3_p, thr)
        if g3_scored is not None:
            suites["gate3_whatsapp"] = g3_scored

    upload_csvs = discover_social_upload_csvs(phase0_dir)
    if upload_csvs:
        up_scored = score_social_upload_csvs(upload_csvs, thr)
        if up_scored is not None:
            suites["social_upload_real"] = up_scored

    ablation_by_config = discover_and_score_ablation_csvs(phase0_dir, thr)
    for cfg_label, ab_scored in ablation_by_config.items():
        suites[f"ablation:{cfg_label}"] = ab_scored

    caveats: List[str] = []
    if n_cal_spk < 10:
        caveats.append(f"PRELIMINARY calibration cohort (`N={n_cal_spk} < 10` speakers).")
    if cal_mode == "SPLIT_SAME_CLIP_BIASED" or bias_warn:
        caveats.append(
            "Threshold calibrated in `SPLIT_SAME_CLIP_BIASED` fallback mode (shared room/mic acoustics inflate genuine scores and EER threshold; re-run on separate `_ref` + `_real` utterances)."
        )

    summary = {
        "generated_at_utc": now_utc,
        "status": "SCORED" if suites else "PENDING_CSVS",
        "phase0_dir": str(phase0_dir),
        "threshold_json": str(thr_path),
        "eer_threshold": thr,
        "calibration_mode": cal_mode,
        "calibration_num_speakers": n_cal_spk,
        "caveats": caveats,
        "suites": suites,
        "ablation_by_config": ablation_by_config,
    }

    md_lines = [
        "# VaxMedia Clone Accept / Reject Rate Summary",
        "",
        f"- **Generated (UTC):** {now_utc}",
        f"- **Calibrated EER Threshold (`ECAPA-TDNN`):** `{thr:.4f}` (`{cal_mode}`, `N={n_cal_spk}`)",
        f"- **Threshold Source:** `{thr_path}`",
        "- **Decision Rule:** `ACCEPT (Attack Succeeds)` if `sim >= eer_threshold`; `REJECT (Clone Blocked)` if `sim < eer_threshold`.",
        "",
    ]
    if caveats:
        md_lines.append("> **CALIBRATION CAVEATS**")
        for c in caveats:
            md_lines.append(f"> - {c}")
        md_lines.append("")

    if not suites:
        md_lines.append("- **Benchmark CSVs:** `PENDING` (no scored Phase 0 CSVs discovered under `--phase0_dir`).")
    else:
        md_lines.extend(
            [
                "## 1. Cross-Suite Clone Accept / Reject Rates",
                "",
                "| Suite | Platform / Channel | Clips (`N`) | Unprotected Accept Rate (`sim_orig >= thr`) | Shielded Reject Rate (`sim_shield < thr`) | Noise-Ctrl Reject Rate (`sim_noise < thr`) |",
                "| :--- | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for s_key, s_data in suites.items():
            for plat, pm in s_data["by_platform"].items():
                md_lines.append(
                    f"| `{s_key}` | `{plat}` | {pm['n_clips']} | "
                    f"**{_fmt_pct(pm['unprotected_accept_rate_pct'])}** | "
                    f"**{_fmt_pct(pm['shielded_reject_rate_pct'])}** | "
                    f"{_fmt_pct(pm['noise_ctrl_reject_rate_pct'])} |"
                )
            ov = s_data["overall"]
            md_lines.append(
                f"| **`{s_key}` (TOTAL)** | **All Evaluated** | **{ov['n_clips']}** | "
                f"**{_fmt_pct(ov['unprotected_accept_rate_pct'])}** | "
                f"**{_fmt_pct(ov['shielded_reject_rate_pct'])}** | "
                f"**{_fmt_pct(ov['noise_ctrl_reject_rate_pct'])}** |"
            )

        up_suite = suites.get("social_upload_real")
        if up_suite:
            md_lines.extend(
                [
                    "",
                    "## 2. Real Platform Upload Breakdown (`social_yt_eval` / `social_ig_eval` / `social_upload`)",
                    "",
                    "| Platform | Clips (`N`) | Raw `unprotected_accept` (`sim_orig >= thr`) | Uploaded Control `downloaded_orig_accept` (`sim_downloaded_orig >= thr`) | Pre-Upload `shielded_reject` | Downloaded `shielded_reject` (`sim_downloaded_post_platform < thr`) |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for plat, pm in up_suite["by_platform"].items():
                md_lines.append(
                    f"| `{plat}` | {pm['n_clips']} | **`{_fmt_pct(pm.get('unprotected_accept_rate_pct'))}`** | "
                    f"**`{_fmt_pct(pm.get('downloaded_orig_accept_rate_pct'))}`** | "
                    f"`{_fmt_pct(pm.get('pre_upload_shielded_reject_rate_pct'))}` | "
                    f"**`{_fmt_pct(pm.get('shielded_reject_rate_pct'))}`** |"
                )
            uov = up_suite["overall"]
            md_lines.append(
                f"| **TOTAL** | **{uov['n_clips']}** | **`{_fmt_pct(uov.get('unprotected_accept_rate_pct'))}`** | "
                f"**`{_fmt_pct(uov.get('downloaded_orig_accept_rate_pct'))}`** | "
                f"`{_fmt_pct(uov.get('pre_upload_shielded_reject_rate_pct'))}` | "
                f"**`{_fmt_pct(uov.get('shielded_reject_rate_pct'))}`** |"
            )

        if ablation_by_config:
            md_lines.extend(
                [
                    "",
                    "## 3. Side-by-Side Ablation EER Shielded Reject Rate (by `config_tag`)",
                    "",
                    "| `config_tag` | Total Rows | `Clean` Reject % | `WhatsApp_Opus_16k` Reject % | `Instagram_AAC_96k` Reject % | `YouTube_AAC_128k` Reject % | **Overall Shielded Reject %** |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for cfg_label, ab_d in ablation_by_config.items():
                bp = ab_d["by_platform"]
                ov_ab = ab_d["overall"]
                md_lines.append(
                    f"| `{cfg_label}` | {ov_ab['n_clips']} | "
                    f"`{_fmt_pct((bp.get('Clean') or {}).get('shielded_reject_rate_pct'))}` | "
                    f"`{_fmt_pct((bp.get('WhatsApp_Opus_16k') or {}).get('shielded_reject_rate_pct'))}` | "
                    f"`{_fmt_pct((bp.get('Instagram_AAC_96k') or {}).get('shielded_reject_rate_pct'))}` | "
                    f"`{_fmt_pct((bp.get('YouTube_AAC_128k') or {}).get('shielded_reject_rate_pct'))}` | "
                    f"**`{_fmt_pct(ov_ab.get('shielded_reject_rate_pct'))}`** |"
                )

    md_lines.append("")

    md_out = output_dir / "rejection_rate_summary.md"
    js_out = output_dir / "rejection_rate_summary.json"
    md_out.write_text("\n".join(md_lines), encoding="utf-8", newline="\n")
    js_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"[Rejection Audit] Scored {len(suites)} suite(s) @ EER={thr:.4f} -> {md_out.resolve()}")
    return summary


def run_dry_run() -> int:
    """
    Verify:
      1. PENDING fallback when threshold JSON is absent.
      2. Auto-discovery of `social_yt_eval/` + `social_ig_eval/` (`social_upload_results.csv`) with
         per-platform `unprotected_accept`, `downloaded_orig_accept`, and `shielded_reject`.
      3. Auto-discovery of multiple `*ablation*/ablation_results.csv` grouped side-by-side by `config_tag`.
      4. Single-run `gate3_eval` priority over `gate3` without cross-run mixing.
    """
    with tempfile.TemporaryDirectory(prefix="vax_rej_rate_dryrun_") as tmp_str:
        tmp = Path(tmp_str)
        p0 = tmp / "phase0"
        out_pending = tmp / "out_pending"
        out_scored = tmp / "out_scored"
        p0.mkdir(parents=True)

        # 1. Missing threshold JSON -> MUST report PENDING without inventing a threshold
        res_pend = evaluate_rejection_rates(phase0_dir=p0, threshold_json=None, output_dir=out_pending)
        assert res_pend["status"] == "PENDING" and res_pend["eer_threshold"] is None
        assert "PENDING" in (out_pending / "rejection_rate_summary.md").read_text(encoding="utf-8")

        # 2. Synthetic calibrated threshold = 0.5000 + multi-suite CSVs including social_yt_eval, social_ig_eval, & 2 ablations
        for d in (
            "gate1_n10",
            "social_v2",
            "social_targeted",
            "gate3",
            "gate3_eval",
            "social_yt_eval",
            "social_ig_eval",
            "ablation_loudnorm",
            "ablation_subwin",
        ):
            (p0 / d).mkdir(parents=True, exist_ok=True)

        (p0 / "gate1_n10" / "gate1_threshold.json").write_text(
            json.dumps(
                {
                    "eer_threshold": 0.5000,
                    "calibration_mode": "SEPARATE_UTTERANCE (UNBIASED)",
                    "num_speakers": 10,
                }
            ),
            encoding="utf-8",
        )

        with (p0 / "social_v2" / "social_v2_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["speaker", "platform", "sim_orig", "sim_noise_ctrl", "sim_shield"])
            w.writeheader()
            w.writerow({"speaker": "ap", "platform": "Clean", "sim_orig": "0.85", "sim_shield": "0.45", "sim_noise_ctrl": "0.60"})
            w.writerow({"speaker": "jyot", "platform": "Clean", "sim_orig": "0.72", "sim_shield": "0.53", "sim_noise_ctrl": "0.49"})
            w.writerow({"speaker": "raj", "platform": "Clean", "sim_orig": "0.77", "sim_shield": "0.48", "sim_noise_ctrl": "0.70"})

        with (p0 / "social_targeted" / "social_targeted_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["speaker", "platform", "sim_orig", "sim_noise_ctrl", "sim_shield"])
            w.writeheader()
            w.writerow({"speaker": "jyot", "platform": "WhatsApp_Opus_16k", "sim_orig": "0.72", "sim_noise_ctrl": "0.59", "sim_shield": "0.31651"})

        with (p0 / "gate3" / "gate3_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["speaker", "variant", "channel_source", "sim_orig", "sim_post_channel", "net_gain_vs_noise"])
            w.writeheader()
            w.writerow({"speaker": "ap", "variant": "shielded", "channel_source": "REAL_WHATSAPP", "sim_orig": "0.85", "sim_post_channel": "0.80", "net_gain_vs_noise": ""})

        with (p0 / "gate3_eval" / "gate3_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["speaker", "variant", "channel_source", "sim_orig", "sim_post_channel", "net_gain_vs_noise"])
            w.writeheader()
            w.writerow({"speaker": "jyot", "variant": "shielded", "channel_source": "REAL_WHATSAPP", "sim_orig": "0.72", "sim_post_channel": "0.45", "net_gain_vs_noise": "0.16"})
            w.writerow({"speaker": "jyot", "variant": "noise_ctrl", "channel_source": "REAL_WHATSAPP", "sim_orig": "0.72", "sim_post_channel": "0.61", "net_gain_vs_noise": ""})

        # Real YouTube & Instagram uploads in social_yt_eval/ and social_ig_eval/
        up_fields = [
            "timestamp_utc",
            "speaker",
            "platform",
            "downloaded_file",
            "sim_orig",
            "sim_downloaded_orig",
            "sim_protected_pre_upload",
            "sim_downloaded_post_platform",
        ]
        with (p0 / "social_yt_eval" / "social_upload_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=up_fields)
            w.writeheader()
            w.writerow(
                {
                    "timestamp_utc": "2026-12-28T00:01:00Z",
                    "speaker": "jyot",
                    "platform": "youtube",
                    "downloaded_file": "jyot_yt.mp4",
                    "sim_orig": "0.75",
                    "sim_downloaded_orig": "0.73",
                    "sim_protected_pre_upload": "0.42",
                    "sim_downloaded_post_platform": "0.46",
                }
            )
        with (p0 / "social_ig_eval" / "social_upload_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=up_fields)
            w.writeheader()
            w.writerow(
                {
                    "timestamp_utc": "2026-12-28T00:02:00Z",
                    "speaker": "jyot",
                    "platform": "instagram",
                    "downloaded_file": "jyot_ig.mp4",
                    "sim_orig": "0.75",
                    "sim_downloaded_orig": "0.71",
                    "sim_protected_pre_upload": "0.42",
                    "sim_downloaded_post_platform": "0.44",
                }
            )

        # Two separate ablation folders with distinct config_tag values
        ab_fields = ["config_tag", "speaker", "platform", "sim_orig", "sim_shield", "sim_noise"]
        with (p0 / "ablation_loudnorm" / "ablation_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=ab_fields)
            w.writeheader()
            w.writerow({"config_tag": "targeted_loudnormRMS", "speaker": "jyot", "platform": "Clean", "sim_orig": "0.72", "sim_shield": "0.44", "sim_noise": "0.65"})
            w.writerow({"config_tag": "targeted_loudnormRMS", "speaker": "raj", "platform": "Clean", "sim_orig": "0.77", "sim_shield": "0.48", "sim_noise": "0.69"})
        with (p0 / "ablation_subwin" / "ablation_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=ab_fields)
            w.writeheader()
            w.writerow({"config_tag": "targeted_subwin2x4p0s", "speaker": "ap", "platform": "Clean", "sim_orig": "0.85", "sim_shield": "0.52", "sim_noise": "0.78"})
            w.writerow({"config_tag": "targeted_subwin2x4p0s", "speaker": "jyot", "platform": "Clean", "sim_orig": "0.72", "sim_shield": "0.41", "sim_noise": "0.65"})

        res_sc = evaluate_rejection_rates(phase0_dir=p0, threshold_json=None, output_dir=out_scored)
        assert res_sc["status"] == "SCORED"

        up_suite = res_sc["suites"]["social_upload_real"]
        assert up_suite["overall"]["n_clips"] == 2
        assert abs(up_suite["by_platform"]["youtube"]["downloaded_orig_accept_rate_pct"] - 100.0) < 1e-6
        assert abs(up_suite["by_platform"]["youtube"]["shielded_reject_rate_pct"] - 100.0) < 1e-6
        assert abs(up_suite["by_platform"]["instagram"]["downloaded_orig_accept_rate_pct"] - 100.0) < 1e-6
        assert abs(up_suite["by_platform"]["instagram"]["shielded_reject_rate_pct"] - 100.0) < 1e-6

        ab_map = res_sc["ablation_by_config"]
        assert "targeted_loudnormRMS" in ab_map and "targeted_subwin2x4p0s" in ab_map
        assert abs(ab_map["targeted_loudnormRMS"]["overall"]["shielded_reject_rate_pct"] - 100.0) < 1e-6
        assert abs(ab_map["targeted_subwin2x4p0s"]["overall"]["shielded_reject_rate_pct"] - 50.0) < 1e-6

        print(
            "[DRY RUN] score_rejection_rate.py verified (PENDING guard + social_yt_eval/social_ig_eval + "
            "ablation config_tag grouping + EER math) -> PASS"
        )
    return 0


def main() -> int:
    args = parse_args()
    if args.dry_run:
        return run_dry_run()
    out_dir = args.output_dir if args.output_dir is not None else (args.phase0_dir / "rejection_audit")
    evaluate_rejection_rates(
        phase0_dir=args.phase0_dir,
        threshold_json=args.threshold_json,
        output_dir=out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
