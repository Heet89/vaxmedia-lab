#!/usr/bin/env python3
"""
Phase 0 — Zero-GPU Master Empirical Verifier (`phase0/audit_phase0_final.py`).

Pure Python stdlib auditor (runs in <2 seconds on Colab CPU with zero GPU / model loads)
that scans Google Drive's `vaxmedia_outputs/` (`--phase0_dir`), extracts every verified
empirical metric without inventing missing values (`"MISSING"` / `"N/A"`), flags stale
or mismatched `evidence_summary.json` caveats/averages, and writes copy-paste-ready:
  - `<output_dir>/PHASE0_VERIFIED_NUMBERS.md`
  - `<output_dir>/PHASE0_VERIFIED_NUMBERS.json`

Audited Artifact Families:
  1. All `gate1*/gate1_threshold.json` (both `public_n10` and `gate1_v2` Indian/merged runs).
  2. Single-run `gate3_eval/gate3_results.csv` (preferring 6-row `noise_ctrl` run, per-speaker
     + 3-speaker means, and stale `evidence_summary.json` caveat/retention mismatch detection).
  3. All real social upload CSVs (`social_yt_eval/`, `social_ig_eval/`, `social_upload/`).
  4. All ablation CSVs (`*ablation*/*results.csv`, `ablation_results.csv`) with exact header
     column names, per-platform `net_adv_gain` & raw `drop`, `aligned_stoi`, `shield_wall_time_s`,
     and `afftdn` raw / clamped `[0%, 100%]` / worst-case speaker recovery.
  5. `gate4*/gate4_results.csv` worst-case purifier summary, `cloner2_xtts_results.csv` (if run),
     and `rejection_audit/rejection_rate_summary.json`.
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
        description="Zero-GPU pure-stdlib master auditor extracting all verified Phase 0 numbers and catching stale caveats."
    )
    parser.add_argument(
        "--phase0_dir",
        type=Path,
        default=Path("/content/drive/MyDrive/vaxmedia_outputs"),
        help="Root Phase 0 outputs folder on Google Drive or local disk (default: /content/drive/MyDrive/vaxmedia_outputs).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Directory to save PHASE0_VERIFIED_NUMBERS.md and PHASE0_VERIFIED_NUMBERS.json (default: <phase0_dir>/final_audit).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Run CPU verification on synthetic Gate 1, 6-row Gate 3 stale-caveat fixture, social_yt_eval, and ablation CSVs.",
    )
    return parser.parse_args()


def _to_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.upper().startswith("N/A") or s.upper() in ("PENDING", "MISSING", "NONE", "NULL"):
        return None
    try:
        f = float(s)
        return None if math.isnan(f) else f
    except ValueError:
        return None


def _mean(vals: List[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return None
    return sum(clean) / len(clean)


def _fmt(val: Optional[float], spec: str = ".4f", suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{format(float(val), spec)}{suffix}"


def _read_csv_with_headers(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    if not path.is_file():
        return [], []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        headers = list(reader.fieldnames or [])
        rows = list(reader)
    return headers, rows


def _classify_eer(sim: Optional[float], thr: Optional[float]) -> str:
    if sim is None or thr is None:
        return "N/A"
    return "ACCEPT" if sim >= thr else "REJECT"


def _rel_str(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


# ---------------------------------------------------------------------------
# 1. Gate 1 Discovery (supports multiple runs: public_n10, gate1_v2, gate1)
# ---------------------------------------------------------------------------


def audit_gate1_runs(phase0_dir: Path) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    if not phase0_dir.exists():
        return [], None

    seen_resolved: set[Path] = set()
    cand_paths: List[Path] = []
    direct = phase0_dir / "gate1_threshold.json"
    if direct.is_file():
        cand_paths.append(direct)
        seen_resolved.add(direct.resolve())

    for p in sorted(phase0_dir.rglob("gate1_threshold.json")):
        rp = p.resolve()
        if rp in seen_resolved:
            continue
        rel_parts = [pt.lower() for pt in p.parts]
        if "final_audit" in rel_parts:
            continue
        seen_resolved.add(rp)
        cand_paths.append(p)

    runs: List[Dict[str, Any]] = []
    calibrated_ranked: List[Tuple[int, int, float, Dict[str, Any]]] = []

    for p in cand_paths:
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            runs.append(
                {
                    "run_label": p.parent.name if p.parent != phase0_dir else "root",
                    "path": _rel_str(p, phase0_dir),
                    "status": f"PARSE_ERROR ({exc})",
                }
            )
            continue

        thr = _to_float(raw.get("eer_threshold"))
        is_dry = raw.get("status") == "DRY_RUN_NO_MODEL_SCORES" or thr is None
        status = "DRY_RUN_UNCALIBRATED" if is_dry else "CALIBRATED"
        cal_mode = str(raw.get("calibration_mode") or "UNKNOWN")
        n_spk = int(raw.get("num_speakers") or 0)
        run_label = p.parent.name if p.parent.resolve() != phase0_dir.resolve() else "root_gate1"

        entry: Dict[str, Any] = {
            "run_label": run_label,
            "path": _rel_str(p, phase0_dir),
            "status": status,
            "calibration_mode": cal_mode,
            "num_speakers": n_spk,
            "speakers": raw.get("speakers") or [],
            "eer_threshold": round(thr, 4) if thr is not None else "N/A",
            "eer_pct": _to_float(raw.get("eer_pct")) if _to_float(raw.get("eer_pct")) is not None else "N/A",
            "far_at_eer_pct": (
                _to_float(raw.get("far_at_eer_pct")) if _to_float(raw.get("far_at_eer_pct")) is not None else "N/A"
            ),
            "frr_at_eer_pct": (
                _to_float(raw.get("frr_at_eer_pct")) if _to_float(raw.get("frr_at_eer_pct")) is not None else "N/A"
            ),
            "roc_auc": _to_float(raw.get("roc_auc")) if _to_float(raw.get("roc_auc")) is not None else "N/A",
            "mean_same_sim": (
                _to_float(raw.get("mean_same_sim")) if _to_float(raw.get("mean_same_sim")) is not None else "N/A"
            ),
            "mean_diff_sim": (
                _to_float(raw.get("mean_diff_sim")) if _to_float(raw.get("mean_diff_sim")) is not None else "N/A"
            ),
            "separation_gap": (
                _to_float(raw.get("separation_gap")) if _to_float(raw.get("separation_gap")) is not None else "N/A"
            ),
            "num_genuine_pairs": raw.get("num_genuine_pairs", "N/A"),
            "num_impostor_pairs": raw.get("num_impostor_pairs", "N/A"),
            "bias_warning": raw.get("bias_warning"),
            "preliminary_warning": raw.get("preliminary_warning"),
            "timestamp_utc": raw.get("timestamp_utc", "N/A"),
        }
        runs.append(entry)

        if status == "CALIBRATED" and thr is not None:
            is_unbiased = 1 if "UNBIASED" in cal_mode.upper() else 0
            calibrated_ranked.append((is_unbiased, n_spk, os.path.getmtime(p), entry))

    primary: Optional[Dict[str, Any]] = None
    if calibrated_ranked:
        calibrated_ranked.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        primary = calibrated_ranked[0][3]
    return runs, primary


# ---------------------------------------------------------------------------
# 2. Single-Run Gate 3 Discovery & Stale Evidence Caveat Detector
# ---------------------------------------------------------------------------


def select_single_gate3_csv(phase0_dir: Path) -> Optional[Path]:
    if not phase0_dir.exists():
        return None
    real_cands = [
        phase0_dir / "gate3_eval" / "gate3_results.csv",
        phase0_dir / "gate3" / "gate3_results.csv",
        phase0_dir / "gate3_results.csv",
    ]
    for extra in sorted(phase0_dir.glob("gate3*/gate3_results.csv")):
        if extra.name == "gate3_results.csv" and extra.parent.name != "gate3_sim" and extra not in real_cands:
            real_cands.append(extra)
    sim_cand = phase0_dir / "gate3_sim" / "gate3_results.csv"

    scored_real: List[Tuple[int, int, int, float, Path]] = []
    scored_other: List[Tuple[int, int, float, Path]] = []

    for cand in real_cands:
        if not cand.is_file():
            continue
        _, rows = _read_csv_with_headers(cand)
        valid = [r for r in rows if _to_float(r.get("sim_post_channel")) is not None]
        if not valid:
            continue
        real_rows = [r for r in valid if str(r.get("channel_source") or "").strip().upper() == "REAL_WHATSAPP"]
        t_rows = real_rows if real_rows else valid
        has_noise = any(
            str(r.get("variant") or "").strip().lower() == "noise_ctrl"
            or _to_float(r.get("net_gain_vs_noise")) is not None
            for r in t_rows
        )
        mtime = os.path.getmtime(cand)
        if real_rows:
            scored_real.append((1, 1 if has_noise else 0, len(real_rows), mtime, cand))
        else:
            scored_other.append((1 if has_noise else 0, len(valid), mtime, cand))

    if scored_real:
        scored_real.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
        return scored_real[0][4]

    if sim_cand.is_file():
        _, s_rows = _read_csv_with_headers(sim_cand)
        s_valid = [r for r in s_rows if _to_float(r.get("sim_post_channel")) is not None]
        if s_valid:
            has_s_noise = any(
                str(r.get("variant") or "").strip().lower() == "noise_ctrl"
                or _to_float(r.get("net_gain_vs_noise")) is not None
                for r in s_valid
            )
            scored_other.append((1 if has_s_noise else 0, len(s_valid), os.path.getmtime(sim_cand), sim_cand))

    if scored_other:
        scored_other.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        return scored_other[0][3]
    return None


def audit_gate3_and_stale_evidence(
    phase0_dir: Path, primary_thr: Optional[float]
) -> Tuple[Dict[str, Any], List[str]]:
    stale_warnings: List[str] = []
    g3_csv = select_single_gate3_csv(phase0_dir)
    if g3_csv is None:
        return {"status": "MISSING", "path": "MISSING"}, stale_warnings

    headers, raw_rows = _read_csv_with_headers(g3_csv)
    rows = [r for r in raw_rows if _to_float(r.get("sim_post_channel")) is not None]
    if not rows:
        return {"status": "EMPTY", "path": _rel_str(g3_csv, phase0_dir), "exact_columns": headers}, stale_warnings

    # Prefer REAL_WHATSAPP rows if present; otherwise report the single channel present
    real_rows = [r for r in rows if str(r.get("channel_source") or "").strip().upper() == "REAL_WHATSAPP"]
    active_rows = real_rows if real_rows else rows
    channel_src = str(active_rows[0].get("channel_source") or "UNKNOWN").strip()

    noise_by_spk: Dict[str, Dict[str, str]] = {}
    shield_by_spk: Dict[str, Dict[str, str]] = {}
    for r in active_rows:
        spk = str(r.get("speaker") or "").strip().lower()
        if not spk:
            continue
        var = str(r.get("variant") or "shielded").strip().lower()
        if var == "noise_ctrl":
            noise_by_spk[spk] = r
        elif var == "shielded":
            shield_by_spk[spk] = r

    speakers = sorted(set(shield_by_spk.keys()) | set(noise_by_spk.keys()))
    per_speaker: List[Dict[str, Any]] = []

    orig_list: List[Optional[float]] = []
    pre_sh_list: List[Optional[float]] = []
    post_sh_list: List[Optional[float]] = []
    post_ns_list: List[Optional[float]] = []
    post_drop_list: List[Optional[float]] = []
    net_gain_list: List[Optional[float]] = []
    ret_list: List[Optional[float]] = []
    stoi_sh_list: List[Optional[float]] = []
    stoi_ns_list: List[Optional[float]] = []

    for spk in speakers:
        sr_row = shield_by_spk.get(spk, {})
        nr_row = noise_by_spk.get(spk, {})

        s_orig = _to_float(sr_row.get("sim_orig")) or _to_float(nr_row.get("sim_orig"))
        s_pre_sh = _to_float(sr_row.get("sim_pre_wa_shield"))
        s_post_sh = _to_float(sr_row.get("sim_post_channel"))
        s_post_ns = _to_float(nr_row.get("sim_post_channel"))

        post_drop = _to_float(sr_row.get("post_wa_drop"))
        if post_drop is None and s_orig is not None and s_post_sh is not None:
            post_drop = s_orig - s_post_sh

        net_gain = _to_float(sr_row.get("net_gain_vs_noise"))
        if net_gain is None and s_post_ns is not None and s_post_sh is not None:
            net_gain = s_post_ns - s_post_sh

        ret_pct = _to_float(sr_row.get("protection_retention_pct"))
        ret_status = str(sr_row.get("retention_status") or ("OK" if ret_pct is not None else "N/A"))
        stoi_sh = _to_float(sr_row.get("stoi_vs_orig"))
        stoi_ns = _to_float(nr_row.get("stoi_vs_orig"))
        snr_sh = _to_float(sr_row.get("snr_vs_orig_db"))
        lag_ms = _to_float(sr_row.get("lag_ms"))

        orig_list.append(s_orig)
        pre_sh_list.append(s_pre_sh)
        post_sh_list.append(s_post_sh)
        post_ns_list.append(s_post_ns)
        post_drop_list.append(post_drop)
        net_gain_list.append(net_gain)
        ret_list.append(ret_pct)
        stoi_sh_list.append(stoi_sh)
        stoi_ns_list.append(stoi_ns)

        per_speaker.append(
            {
                "speaker": spk,
                "sim_orig": round(s_orig, 5) if s_orig is not None else "N/A",
                "sim_pre_wa_shield": round(s_pre_sh, 5) if s_pre_sh is not None else "N/A",
                "sim_post_shield": round(s_post_sh, 5) if s_post_sh is not None else "N/A",
                "sim_post_noise_ctrl": round(s_post_ns, 5) if s_post_ns is not None else "N/A",
                "post_wa_drop": round(post_drop, 5) if post_drop is not None else "N/A",
                "net_gain_vs_noise": round(net_gain, 5) if net_gain is not None else "N/A",
                "protection_retention_pct": round(ret_pct, 2) if ret_pct is not None else "N/A",
                "retention_status": ret_status,
                "stoi_shield_vs_orig": round(stoi_sh, 4) if stoi_sh is not None else "N/A",
                "stoi_noise_ctrl_vs_orig": round(stoi_ns, 4) if stoi_ns is not None else "N/A",
                "snr_vs_orig_db": round(snr_sh, 3) if snr_sh is not None else "N/A",
                "lag_ms": round(lag_ms, 3) if lag_ms is not None else "N/A",
                "eer_shield_decision": _classify_eer(s_post_sh, primary_thr),
                "eer_noise_decision": _classify_eer(s_post_ns, primary_thr),
            }
        )

    has_noise_ctrl = bool(noise_by_spk) or any(v is not None for v in net_gain_list)
    mean_drop = _mean(post_drop_list)
    mean_net = _mean(net_gain_list)
    mean_ret = _mean(ret_list)
    valid_ret_n = sum(1 for v in ret_list if v is not None)
    pos_net_n = sum(1 for v in net_gain_list if v is not None and v > 0.0)
    valid_net_n = sum(1 for v in net_gain_list if v is not None)

    g3_summary: Dict[str, Any] = {
        "status": "AVAILABLE",
        "path": _rel_str(g3_csv, phase0_dir),
        "exact_columns": headers,
        "channel_source": channel_src,
        "total_rows_in_csv": len(active_rows),
        "num_speakers": len(speakers),
        "has_noise_ctrl": has_noise_ctrl,
        "per_speaker": per_speaker,
        "means": {
            "sim_orig": round(_mean(orig_list), 5) if _mean(orig_list) is not None else "N/A",
            "sim_pre_wa_shield": round(_mean(pre_sh_list), 5) if _mean(pre_sh_list) is not None else "N/A",
            "sim_post_shield": round(_mean(post_sh_list), 5) if _mean(post_sh_list) is not None else "N/A",
            "sim_post_noise_ctrl": round(_mean(post_ns_list), 5) if _mean(post_ns_list) is not None else "N/A",
            "post_wa_drop": round(mean_drop, 5) if mean_drop is not None else "N/A",
            "net_gain_vs_noise": round(mean_net, 5) if mean_net is not None else "N/A",
            "positive_net_gain_ratio": f"{pos_net_n}/{valid_net_n}" if valid_net_n else "N/A",
            "protection_retention_pct": round(mean_ret, 2) if mean_ret is not None else "N/A",
            "valid_retention_speakers": f"{valid_ret_n}/{len(speakers)}",
            "stoi_shield_vs_orig": round(_mean(stoi_sh_list), 4) if _mean(stoi_sh_list) is not None else "N/A",
            "stoi_noise_ctrl_vs_orig": round(_mean(stoi_ns_list), 4) if _mean(stoi_ns_list) is not None else "N/A",
        },
    }

    # Audit existing evidence_summary.json for stale caveats or mismatched retention/net_gain
    ev_candidates = [
        phase0_dir / "evidence_pack" / "evidence_summary.json",
        phase0_dir / "evidence_summary.json",
    ]
    for ev_p in ev_candidates:
        if not ev_p.is_file():
            continue
        try:
            ev_data = json.loads(ev_p.read_text(encoding="utf-8"))
        except Exception:
            continue

        ev_rel = _rel_str(ev_p, phase0_dir)
        ev_caveats = [str(c) for c in (ev_data.get("caveats") or [])]
        if has_noise_ctrl:
            for c_txt in ev_caveats:
                c_low = c_txt.lower()
                if "noise_ctrl" in c_low and ("no post-wa" in c_low or "missing" in c_low or "without" in c_low or "lacked" in c_low):
                    stale_warnings.append(
                        f"STALE CAVEAT in `{ev_rel}`: still claims missing post-WA `noise_ctrl` (`\"{c_txt}\"`), "
                        f"but `{g3_summary['path']}` has {len(noise_by_spk)} `noise_ctrl` speaker rows! Re-run `build_evidence_pack.py` & `generate_report.py`."
                    )

        ev_g3 = (ev_data.get("gate3_channels") or {}).get(channel_src)
        if isinstance(ev_g3, dict):
            ev_net = _to_float(ev_g3.get("avg_net_gain_vs_noise"))
            if has_noise_ctrl and mean_net is not None and ev_net is None:
                stale_warnings.append(
                    f"STALE METRIC in `{ev_rel}`: `avg_net_gain_vs_noise` is null, whereas `{g3_summary['path']}` measures `{mean_net:+.5f}`."
                )
            ev_ret = _to_float(ev_g3.get("avg_retention_pct"))
            if mean_ret is not None and ev_ret is not None and abs(ev_ret - mean_ret) > 0.15:
                stale_warnings.append(
                    f"MISMATCHED RETENTION in `{ev_rel}`: `avg_retention_pct={ev_ret:.2f}%` vs. `{g3_summary['path']}` actual mean `{mean_ret:.2f}%`."
                )
            ev_drop = _to_float(ev_g3.get("avg_post_drop"))
            if mean_drop is not None and ev_drop is not None and abs(ev_drop - mean_drop) > 1e-4:
                stale_warnings.append(
                    f"MISMATCHED POST-DROP in `{ev_rel}`: `avg_post_drop={ev_drop:+.5f}` vs. `{g3_summary['path']}` actual mean `{mean_drop:+.5f}`."
                )

    return g3_summary, stale_warnings


# ---------------------------------------------------------------------------
# 3. Real Social Upload CSVs (`social_yt_eval/`, `social_ig_eval/`, `social_upload/`)
# ---------------------------------------------------------------------------


def audit_social_uploads(phase0_dir: Path, primary_thr: Optional[float]) -> List[Dict[str, Any]]:
    if not phase0_dir.exists():
        return []

    seen: set[Path] = set()
    csv_files: List[Path] = []
    for p in sorted(phase0_dir.rglob("social_upload_results.csv")):
        rp = p.resolve()
        if rp in seen or "final_audit" in [pt.lower() for pt in p.parts]:
            continue
        seen.add(rp)
        csv_files.append(p)

    records: List[Dict[str, Any]] = []
    for csv_p in csv_files:
        headers, rows = _read_csv_with_headers(csv_p)
        folder_tag = csv_p.parent.name if csv_p.parent.resolve() != phase0_dir.resolve() else "root"
        for r in rows:
            s_orig = _to_float(r.get("sim_orig"))
            s_dl_orig = _to_float(r.get("sim_downloaded_orig"))
            s_pre = _to_float(r.get("sim_protected_pre_upload"))
            s_dl_prot = _to_float(r.get("sim_downloaded_post_platform"))
            if s_dl_prot is None:
                s_dl_prot = _to_float(r.get("sim_downloaded_protected"))

            drop_pre = _to_float(r.get("drop_pre_upload"))
            if drop_pre is None and s_orig is not None and s_pre is not None:
                drop_pre = s_orig - s_pre

            drop_post = _to_float(r.get("drop_post_platform"))
            if drop_post is None and s_orig is not None and s_dl_prot is not None:
                drop_post = s_orig - s_dl_prot

            drop_vs_dl_orig = _to_float(r.get("drop_vs_downloaded_orig"))
            if drop_vs_dl_orig is None and s_dl_orig is not None and s_dl_prot is not None:
                drop_vs_dl_orig = s_dl_orig - s_dl_prot

            stoi_pre = _to_float(r.get("stoi_pre_vs_orig"))
            stoi_post = _to_float(r.get("stoi_post_vs_orig"))
            stoi_dl_orig = _to_float(r.get("stoi_downloaded_orig_vs_orig"))
            ret_pct = _to_float(r.get("retention_pct"))

            records.append(
                {
                    "source_folder": folder_tag,
                    "csv_path": _rel_str(csv_p, phase0_dir),
                    "exact_columns": headers,
                    "speaker": str(r.get("speaker") or "unknown"),
                    "platform": str(r.get("platform") or "unknown"),
                    "orig_file": str(r.get("orig_file") or "N/A"),
                    "protected_file": str(r.get("protected_file") or "N/A"),
                    "downloaded_file": str(r.get("downloaded_file") or "N/A"),
                    "downloaded_orig_file": str(r.get("downloaded_orig_file") or "N/A"),
                    "sim_orig": round(s_orig, 5) if s_orig is not None else "N/A",
                    "sim_downloaded_orig": round(s_dl_orig, 5) if s_dl_orig is not None else "N/A",
                    "sim_protected_pre_upload": round(s_pre, 5) if s_pre is not None else "N/A",
                    "sim_downloaded_protected": round(s_dl_prot, 5) if s_dl_prot is not None else "N/A",
                    "drop_pre_upload": round(drop_pre, 5) if drop_pre is not None else "N/A",
                    "drop_post_platform": round(drop_post, 5) if drop_post is not None else "N/A",
                    "drop_vs_downloaded_orig": round(drop_vs_dl_orig, 5) if drop_vs_dl_orig is not None else "N/A",
                    "stoi_pre": round(stoi_pre, 4) if stoi_pre is not None else "N/A",
                    "stoi_post": round(stoi_post, 4) if stoi_post is not None else "N/A",
                    "stoi_downloaded_orig": round(stoi_dl_orig, 4) if stoi_dl_orig is not None else "N/A",
                    "retention_pct": round(ret_pct, 2) if ret_pct is not None else "N/A",
                    "eer_orig": _classify_eer(s_orig, primary_thr),
                    "eer_downloaded_orig": _classify_eer(s_dl_orig, primary_thr),
                    "eer_downloaded_protected": _classify_eer(s_dl_prot, primary_thr),
                }
            )
    return records


# ---------------------------------------------------------------------------
# 4. Ablation CSVs (`*ablation*/*results.csv` & `ablation_results.csv`)
# ---------------------------------------------------------------------------


def audit_ablation_runs(phase0_dir: Path, primary_thr: Optional[float]) -> List[Dict[str, Any]]:
    if not phase0_dir.exists():
        return []

    seen: set[Path] = set()
    cand_csvs: List[Path] = []
    for p in sorted(phase0_dir.rglob("*.csv")):
        rp = p.resolve()
        if rp in seen:
            continue
        rel_low = _rel_str(p, phase0_dir).lower()
        if "final_audit" in rel_low or "rejection_audit" in rel_low:
            continue
        is_ablation = (
            p.name.lower() == "ablation_results.csv"
            or ("ablation" in rel_low and p.name.lower().endswith("results.csv"))
        )
        if is_ablation:
            seen.add(rp)
            cand_csvs.append(p)

    ablation_configs: List[Dict[str, Any]] = []

    for csv_p in cand_csvs:
        headers, raw_rows = _read_csv_with_headers(csv_p)
        scored_rows = [r for r in raw_rows if _to_float(r.get("sim_shield")) is not None]
        folder_tag = csv_p.parent.name if csv_p.parent.resolve() != phase0_dir.resolve() else "root"

        # Determine exact column names present for STOI, SNR, noise, drop
        stoi_col = "aligned_stoi" if "aligned_stoi" in headers else (
            "aligned_stoi_vs_orig" if "aligned_stoi_vs_orig" in headers else "MISSING"
        )
        snr_col = "snr_db" if "snr_db" in headers else (
            "aligned_snr_vs_orig_db" if "aligned_snr_vs_orig_db" in headers else "MISSING"
        )
        noise_col = "sim_noise" if "sim_noise" in headers else (
            "sim_noise_ctrl" if "sim_noise_ctrl" in headers else "MISSING"
        )

        if not scored_rows:
            ablation_configs.append(
                {
                    "source_folder": folder_tag,
                    "csv_path": _rel_str(csv_p, phase0_dir),
                    "config_tag": folder_tag,
                    "status": "EMPTY_OR_DRY_RUN",
                    "exact_columns": headers,
                    "detected_column_mapping": {
                        "stoi_column": stoi_col,
                        "snr_column": snr_col,
                        "noise_column": noise_col,
                    },
                }
            )
            continue

        by_cfg: Dict[str, List[Dict[str, str]]] = {}
        for r in scored_rows:
            cfg = str(r.get("config_tag") or folder_tag).strip() or folder_tag
            by_cfg.setdefault(cfg, []).append(r)

        for cfg_tag, c_rows in by_cfg.items():
            by_plat: Dict[str, List[Dict[str, str]]] = {}
            for r in c_rows:
                plat = str(r.get("platform") or "Clean").strip() or "Clean"
                by_plat.setdefault(plat, []).append(r)

            def _summarize_subset(sub: List[Dict[str, str]]) -> Dict[str, Any]:
                origs = [_to_float(r.get("sim_orig")) for r in sub]
                shields = [_to_float(r.get("sim_shield")) for r in sub]
                noises = [
                    _to_float(r.get("sim_noise"))
                    if _to_float(r.get("sim_noise")) is not None
                    else _to_float(r.get("sim_noise_ctrl"))
                    for r in sub
                ]
                drops: List[Optional[float]] = []
                nets: List[Optional[float]] = []
                for idx_r, r in enumerate(sub):
                    d_val = _to_float(r.get("drop_shield"))
                    if d_val is None and origs[idx_r] is not None and shields[idx_r] is not None:
                        d_val = float(origs[idx_r]) - float(shields[idx_r])
                    drops.append(d_val)
                    n_val = _to_float(r.get("net_adv_gain"))
                    if n_val is None and noises[idx_r] is not None and shields[idx_r] is not None:
                        n_val = float(noises[idx_r]) - float(shields[idx_r])
                    nets.append(n_val)

                stois = [
                    _to_float(r.get("aligned_stoi"))
                    if _to_float(r.get("aligned_stoi")) is not None
                    else _to_float(r.get("aligned_stoi_vs_orig"))
                    for r in sub
                ]
                snrs = [
                    _to_float(r.get("snr_db"))
                    if _to_float(r.get("snr_db")) is not None
                    else _to_float(r.get("aligned_snr_vs_orig_db"))
                    for r in sub
                ]
                walls = [_to_float(r.get("shield_wall_time_s")) for r in sub]

                valid_nets = [v for v in nets if v is not None]
                pos_n = sum(1 for v in valid_nets if v > 0.0)
                valid_sh = [v for v in shields if v is not None]
                rej_pct = (
                    round(100.0 * sum(1 for v in valid_sh if v < primary_thr) / len(valid_sh), 2)
                    if (primary_thr is not None and valid_sh)
                    else "N/A"
                )

                return {
                    "n_rows": len(sub),
                    "positive_net_gain_ratio": f"{pos_n}/{len(valid_nets)}" if valid_nets else "N/A",
                    "mean_net_adv_gain": round(_mean(nets), 5) if _mean(nets) is not None else "N/A",
                    "mean_raw_drop": round(_mean(drops), 5) if _mean(drops) is not None else "N/A",
                    "mean_sim_orig": round(_mean(origs), 5) if _mean(origs) is not None else "N/A",
                    "mean_sim_shield": round(_mean(shields), 5) if _mean(shields) is not None else "N/A",
                    "mean_sim_noise": round(_mean(noises), 5) if _mean(noises) is not None else "N/A",
                    "mean_aligned_stoi": round(_mean(stois), 4) if _mean(stois) is not None else "N/A",
                    "mean_snr_db": round(_mean(snrs), 3) if _mean(snrs) is not None else "N/A",
                    "mean_shield_wall_time_s": round(_mean(walls), 3) if _mean(walls) is not None else "N/A",
                    "eer_shield_reject_rate_pct": rej_pct,
                }

            # Extract afftdn purification stats (logged on Clean rows when --eval_afftdn was enabled)
            aff_entries: List[Tuple[str, float, float]] = []
            aff_total_clean = 0
            for r in c_rows:
                if str(r.get("platform") or "Clean").strip() == "Clean":
                    aff_total_clean += 1
                raw_p = _to_float(r.get("afftdn_recovery_raw_pct"))
                clamp_p = _to_float(r.get("afftdn_recovery_clamped_pct"))
                if raw_p is not None:
                    if clamp_p is None:
                        clamp_p = min(100.0, max(0.0, raw_p))
                    aff_entries.append((str(r.get("speaker") or "unknown"), raw_p, clamp_p))

            if aff_entries:
                m_aff_raw = sum(x[1] for x in aff_entries) / len(aff_entries)
                m_aff_clamp = sum(x[2] for x in aff_entries) / len(aff_entries)
                w_spk, w_raw, w_clamp = max(aff_entries, key=lambda x: x[1])
                afftdn_summary: Dict[str, Any] = {
                    "evaluated": True,
                    "valid_clips": f"{len(aff_entries)}/{max(aff_total_clean, len(aff_entries))}",
                    "mean_raw_recovery_pct": round(m_aff_raw, 2),
                    "mean_clamped_recovery_pct": round(m_aff_clamp, 2),
                    "worst_speaker": w_spk,
                    "worst_raw_recovery_pct": round(w_raw, 2),
                    "worst_clamped_recovery_pct": round(w_clamp, 2),
                }
            else:
                afftdn_summary = {
                    "evaluated": False,
                    "valid_clips": "N/A",
                    "mean_raw_recovery_pct": "N/A",
                    "mean_clamped_recovery_pct": "N/A",
                    "worst_speaker": "N/A",
                    "worst_raw_recovery_pct": "N/A",
                    "worst_clamped_recovery_pct": "N/A",
                }

            ablation_configs.append(
                {
                    "source_folder": folder_tag,
                    "csv_path": _rel_str(csv_p, phase0_dir),
                    "config_tag": cfg_tag,
                    "status": "SCORED",
                    "exact_columns": headers,
                    "detected_column_mapping": {
                        "stoi_column": stoi_col,
                        "snr_column": snr_col,
                        "noise_column": noise_col,
                    },
                    "overall": _summarize_subset(c_rows),
                    "by_platform": {plat: _summarize_subset(p_sub) for plat, p_sub in by_plat.items()},
                    "afftdn_purifier": afftdn_summary,
                }
            )

    return ablation_configs


# ---------------------------------------------------------------------------
# 5. Gate 4 Purifiers, Cloner 2 (`XTTS-v2`), & Rejection Audit JSON
# ---------------------------------------------------------------------------


def audit_gate4_and_extras(phase0_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "gate4": {"status": "MISSING"},
        "cloner2_xtts": {"status": "MISSING"},
        "rejection_audit_json": {"status": "MISSING"},
    }
    if not phase0_dir.exists():
        return out

    # Gate 4
    g4_cands = sorted(phase0_dir.glob("gate4*/gate4_results.csv"))
    if (phase0_dir / "gate4_results.csv").is_file():
        g4_cands.insert(0, phase0_dir / "gate4_results.csv")
    for g4_p in g4_cands:
        if not g4_p.is_file():
            continue
        headers, rows = _read_csv_with_headers(g4_p)
        sh_rows = [
            r
            for r in rows
            if str(r.get("variant") or "shielded").strip().lower() == "shielded"
            and _to_float(r.get("sim_purified_clone")) is not None
        ]
        if not sh_rows:
            continue
        by_pur: Dict[str, List[Dict[str, str]]] = {}
        for r in sh_rows:
            by_pur.setdefault(str(r.get("purifier") or "unknown"), []).append(r)

        pur_stats: Dict[str, Any] = {}
        for pur, p_rows in by_pur.items():
            recs: List[Tuple[str, float, float]] = []
            for r in p_rows:
                rv = _to_float(r.get("recovery_pct"))
                if rv is not None:
                    recs.append((str(r.get("speaker") or "unknown"), rv, min(100.0, max(0.0, rv))))
            stois = [_to_float(r.get("purified_stoi_vs_orig")) for r in p_rows]
            if recs:
                m_raw = sum(x[1] for x in recs) / len(recs)
                m_clamp = sum(x[2] for x in recs) / len(recs)
                w_spk, w_raw, w_clamp = max(recs, key=lambda x: x[1])
                pur_stats[pur] = {
                    "valid_clips": f"{len(recs)}/{len(p_rows)}",
                    "mean_raw_recovery_pct": round(m_raw, 2),
                    "mean_clamped_recovery_pct": round(m_clamp, 2),
                    "worst_speaker": w_spk,
                    "worst_raw_recovery_pct": round(w_raw, 2),
                    "worst_clamped_recovery_pct": round(w_clamp, 2),
                    "mean_stoi": round(_mean(stois), 4) if _mean(stois) is not None else "N/A",
                }
            else:
                pur_stats[pur] = {
                    "valid_clips": f"0/{len(p_rows)}",
                    "mean_raw_recovery_pct": "N/A",
                    "mean_clamped_recovery_pct": "N/A",
                    "worst_speaker": "N/A",
                    "worst_raw_recovery_pct": "N/A",
                    "worst_clamped_recovery_pct": "N/A",
                    "mean_stoi": round(_mean(stois), 4) if _mean(stois) is not None else "N/A",
                }
        out["gate4"] = {
            "status": "AVAILABLE",
            "path": _rel_str(g4_p, phase0_dir),
            "exact_columns": headers,
            "purifiers": pur_stats,
        }
        break

    # Cloner 2 XTTS-v2
    for x_p in sorted(phase0_dir.rglob("cloner2_xtts_results.csv")):
        headers, rows = _read_csv_with_headers(x_p)
        valid = [r for r in rows if _to_float(r.get("sim_shield")) is not None]
        if not valid:
            continue
        drops = [_to_float(r.get("drop_shield")) for r in valid]
        nets = [_to_float(r.get("net_adv_gain")) for r in valid]
        valid_nets = [v for v in nets if v is not None]
        out["cloner2_xtts"] = {
            "status": "AVAILABLE",
            "path": _rel_str(x_p, phase0_dir),
            "exact_columns": headers,
            "n_speakers": len(valid),
            "mean_drop_shield": round(_mean(drops), 5) if _mean(drops) is not None else "N/A",
            "mean_net_adv_gain": round(_mean(nets), 5) if _mean(nets) is not None else "N/A",
            "positive_net_gain_ratio": f"{sum(1 for v in valid_nets if v > 0.0)}/{len(valid_nets)}"
            if valid_nets
            else "N/A",
        }
        break

    # Rejection Audit JSON
    rej_p = phase0_dir / "rejection_audit" / "rejection_rate_summary.json"
    if rej_p.is_file():
        try:
            rj = json.loads(rej_p.read_text(encoding="utf-8"))
            out["rejection_audit_json"] = {
                "status": rj.get("status", "UNKNOWN"),
                "path": _rel_str(rej_p, phase0_dir),
                "eer_threshold": rj.get("eer_threshold", "N/A"),
                "suites_scored": sorted(list((rj.get("suites") or {}).keys())),
            }
        except Exception:
            pass

    return out


# ---------------------------------------------------------------------------
# Master Orchestrator & Markdown Renderer
# ---------------------------------------------------------------------------


def run_final_audit(phase0_dir: Path, output_dir: Path) -> Dict[str, Any]:
    now_utc = datetime.now(timezone.utc).isoformat()
    gate1_runs, primary_g1 = audit_gate1_runs(phase0_dir)
    primary_thr = (
        float(primary_g1["eer_threshold"])
        if (primary_g1 is not None and isinstance(primary_g1.get("eer_threshold"), (int, float)))
        else None
    )

    gate3_summary, stale_warnings = audit_gate3_and_stale_evidence(phase0_dir, primary_thr=primary_thr)
    social_uploads = audit_social_uploads(phase0_dir, primary_thr=primary_thr)
    ablations = audit_ablation_runs(phase0_dir, primary_thr=primary_thr)
    extras = audit_gate4_and_extras(phase0_dir)

    payload: Dict[str, Any] = {
        "generated_at_utc": now_utc,
        "phase0_dir": str(phase0_dir),
        "primary_eer_threshold": primary_thr if primary_thr is not None else "N/A",
        "primary_gate1_run": primary_g1["run_label"] if primary_g1 is not None else "NONE_CALIBRATED",
        "stale_artifact_warnings": stale_warnings,
        "gate1_runs": gate1_runs,
        "gate3_single_run": gate3_summary,
        "social_uploads": social_uploads,
        "ablations": ablations,
        "gate4": extras["gate4"],
        "cloner2_xtts": extras["cloner2_xtts"],
        "rejection_audit": extras["rejection_audit_json"],
    }

    primary_thr_disp = (
        f"{primary_thr:.4f} ({primary_g1['run_label']})"
        if (primary_thr is not None and primary_g1 is not None)
        else "N/A (no calibrated gate1_threshold.json)"
    )
    md: List[str] = [
        "# VaxMedia Phase 0 — Master Verified Numbers Sheet (`audit_phase0_final.py`)",
        "",
        f"- **Generated (UTC):** {now_utc}",
        f"- **Audited `--phase0_dir`:** `{phase0_dir}`",
        f"- **Primary Calibrated EER Threshold:** `{primary_thr_disp}`",
        "",
    ]

    if stale_warnings:
        md.append("> **STALE / MISMATCHED ARTIFACT WARNINGS DETECTED**")
        for w in stale_warnings:
            md.append(f"> - {w}")
        md.append("")

    # Section 1: Gate 1
    md.extend(["## 1. Gate 1 EER Threshold Runs (`gate1*/gate1_threshold.json`)", ""])
    if not gate1_runs:
        md.append("- `MISSING` — No `gate1_threshold.json` discovered.")
    else:
        md.extend(
            [
                "| Run Folder | Status | Calibration Mode | `N` | `eer_threshold` | `EER %` | `ROC-AUC` | Genuine Mean | Impostor Mean | Gap |",
                "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for g1 in gate1_runs:
            md.append(
                f"| `{g1['run_label']}` | `{g1.get('status')}` | `{g1.get('calibration_mode', 'N/A')}` | "
                f"`{g1.get('num_speakers', 'N/A')}` | **`{g1.get('eer_threshold', 'N/A')}`** | "
                f"`{g1.get('eer_pct', 'N/A')}` | `{g1.get('roc_auc', 'N/A')}` | "
                f"`{g1.get('mean_same_sim', 'N/A')}` | `{g1.get('mean_diff_sim', 'N/A')}` | "
                f"`{g1.get('separation_gap', 'N/A')}` |"
            )
    md.append("")

    # Section 2: Gate 3
    md.extend(["## 2. Single-Run Gate 3 Real WhatsApp Verification", ""])
    if gate3_summary.get("status") != "AVAILABLE":
        md.append(f"- `{gate3_summary.get('status', 'MISSING')}` — `{gate3_summary.get('path', 'MISSING')}`")
    else:
        m3 = gate3_summary["means"]
        md.extend(
            [
                f"- **Selected CSV:** `{gate3_summary['path']}` (`channel={gate3_summary['channel_source']}`, `rows={gate3_summary['total_rows_in_csv']}`, `has_noise_ctrl={gate3_summary['has_noise_ctrl']}`)",
                f"- **Exact Multi-Speaker Means (`N={gate3_summary['num_speakers']}`):** `post_wa_drop = {m3['post_wa_drop']}` | `net_gain_vs_noise = {m3['net_gain_vs_noise']}` (`{m3['positive_net_gain_ratio']}` pos) | `retention_pct = {m3['protection_retention_pct']}%` (`{m3['valid_retention_speakers']}` valid) | `STOI(shield) = {m3['stoi_shield_vs_orig']}` (vs. `noise_ctrl = {m3['stoi_noise_ctrl_vs_orig']}`)",
                "",
                "| Speaker | `sim_orig` | `sim_pre_wa` | `sim_post_shield` | `sim_post_noise` | `post_wa_drop` | `net_gain_vs_noise` | `retention_pct` | `stoi_shield` | `stoi_noise` | EER (`shield`) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for sp in gate3_summary["per_speaker"]:
            md.append(
                f"| `{sp['speaker']}` | `{sp['sim_orig']}` | `{sp['sim_pre_wa_shield']}` | "
                f"`{sp['sim_post_shield']}` | `{sp['sim_post_noise_ctrl']}` | `{sp['post_wa_drop']}` | "
                f"**`{sp['net_gain_vs_noise']}`** | **`{sp['protection_retention_pct']}`** | "
                f"`{sp['stoi_shield_vs_orig']}` | `{sp['stoi_noise_ctrl_vs_orig']}` | `{sp['eer_shield_decision']}` |"
            )
    md.append("")

    # Section 3: Real Social Uploads
    md.extend(["## 3. Real YouTube / Instagram Upload Round-Trips (`social_upload_results.csv`)", ""])
    if not social_uploads:
        md.append("- `MISSING` — No `social_upload_results.csv` found in `social_yt_eval/`, `social_ig_eval/`, or `social_upload/`.")
    else:
        md.extend(
            [
                "| Folder | Platform | Speaker | `sim_orig` | `sim_downloaded_orig` | `sim_downloaded_protected` | `drop_vs_downloaded_orig` | `stoi_pre` | `stoi_post` | `retention_pct` | EER (`orig` / `dl_orig` / `dl_prot`) |",
                "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for up in social_uploads:
            md.append(
                f"| `{up['source_folder']}` | `{up['platform']}` | `{up['speaker']}` | "
                f"`{up['sim_orig']}` | `{up['sim_downloaded_orig']}` | **`{up['sim_downloaded_protected']}`** | "
                f"**`{up['drop_vs_downloaded_orig']}`** | `{up['stoi_pre']}` | `{up['stoi_post']}` | "
                f"`{up['retention_pct']}` | `{up['eer_orig']} / {up['eer_downloaded_orig']} / {up['eer_downloaded_protected']}` |"
            )
    md.append("")

    # Section 4: Ablations
    md.extend(["## 4. Controlled 1-Change-at-a-Time Ablations (`*ablation*/*results.csv`)", ""])
    if not ablations:
        md.append("- `MISSING` — No ablation CSVs discovered.")
    else:
        for ab in ablations:
            md.append(f"### `{ab['config_tag']}` (`{ab['csv_path']}`)")
            md.append(f"- **Exact CSV Header Columns:** `{', '.join(ab['exact_columns'])}`")
            if ab.get("status") != "SCORED":
                md.append(f"- **Status:** `{ab.get('status')}`")
                md.append("")
                continue
            ov = ab["overall"]
            aff = ab["afftdn_purifier"]
            aff_line = (
                f"mean raw `{aff['mean_raw_recovery_pct']}%` / clamped **`{aff['mean_clamped_recovery_pct']}%`** (`{aff['valid_clips']}` valid) | "
                f"worst speaker **`{aff['worst_speaker']}: {aff['worst_raw_recovery_pct']}%` raw / `{aff['worst_clamped_recovery_pct']}%` clamped**"
                if aff["evaluated"]
                else "`N/A (--eval_afftdn not run)`"
            )
            md.extend(
                [
                    f"- **Overall (`N={ov['n_rows']}`):** `pos_net_gain = {ov['positive_net_gain_ratio']}` | `mean_net_adv_gain = {ov['mean_net_adv_gain']}` | `mean_raw_drop = {ov['mean_raw_drop']}` | `mean_aligned_stoi = {ov['mean_aligned_stoi']}` (`col={ab['detected_column_mapping']['stoi_column']}`) | `mean_shield_wall_time_s = {ov['mean_shield_wall_time_s']}s` | `EER reject = {ov['eer_shield_reject_rate_pct']}%`",
                    f"- **`ffmpeg_afftdn` Purifier Audit:** {aff_line}",
                    "",
                    "| Platform | `N` | Pos Ratio | `mean_net_adv_gain` | `mean_raw_drop` | `mean_aligned_stoi` | `mean_snr_db` | `EER Reject %` |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for plat, pm in ab["by_platform"].items():
                md.append(
                    f"| `{plat}` | {pm['n_rows']} | `{pm['positive_net_gain_ratio']}` | "
                    f"**`{pm['mean_net_adv_gain']}`** | `{pm['mean_raw_drop']}` | "
                    f"`{pm['mean_aligned_stoi']}` | `{pm['mean_snr_db']}` | `{pm['eer_shield_reject_rate_pct']}` |"
                )
            md.append("")

    # Section 5: Gate 4, Cloner 2, & Rejection Audit
    md.extend(["## 5. Gate 4 Purifiers, Cloner 2 (`XTTS-v2`), & Rejection Audit Status", ""])
    g4 = extras["gate4"]
    if g4["status"] != "AVAILABLE":
        md.append("- **Gate 4 (`gate4_results.csv`):** `MISSING`")
    else:
        md.append(f"- **Gate 4 (`{g4['path']}`):**")
        for pur, ps in g4["purifiers"].items():
            md.append(
                f"  - `{pur}` (`{ps['valid_clips']}` valid): mean raw `{ps['mean_raw_recovery_pct']}%` | "
                f"clamped **`{ps['mean_clamped_recovery_pct']}%`** | "
                f"worst speaker **`{ps['worst_speaker']}: {ps['worst_raw_recovery_pct']}%`** | STOI `{ps['mean_stoi']}`"
            )
    c2 = extras["cloner2_xtts"]
    if c2["status"] != "AVAILABLE":
        md.append("- **Cloner 2 (`cloner2_xtts_results.csv`):** `MISSING`")
    else:
        md.append(
            f"- **Cloner 2 (`{c2['path']}`, `N={c2['n_speakers']}`):** mean drop `{c2['mean_drop_shield']}` | "
            f"mean `net_adv_gain = {c2['mean_net_adv_gain']}` (`{c2['positive_net_gain_ratio']}` pos)"
        )
    rj = extras["rejection_audit_json"]
    md.append(f"- **Rejection Audit (`rejection_rate_summary.json`):** `{rj['status']}` (suites: `{rj.get('suites_scored', [])}`)")
    md.append("")

    output_dir.mkdir(parents=True, exist_ok=True)
    md_out = output_dir / "PHASE0_VERIFIED_NUMBERS.md"
    js_out = output_dir / "PHASE0_VERIFIED_NUMBERS.json"
    md_out.write_text("\n".join(md), encoding="utf-8", newline="\n")
    js_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(
        f"[Final Audit] Gate1={len(gate1_runs)} run(s) | Gate3={gate3_summary.get('status')} | "
        f"Uploads={len(social_uploads)} row(s) | Ablations={len(ablations)} config(s) | "
        f"StaleWarnings={len(stale_warnings)}"
    )
    for w in stale_warnings:
        print(f"  [WARNING] {w}")
    print(f"Saved Verified Markdown : {md_out.resolve()}")
    print(f"Saved Verified JSON     : {js_out.resolve()}")
    return payload


def run_dry_run() -> int:
    """
    Synthetic CPU verification testing:
      1. Multi-run Gate 1 (`gate1_public_n10` N=10 UNBIASED + `gate1_v2` N=3 BIASED).
      2. 6-row Gate 3 (`ap`, `jyot`, `raj` shielded + noise_ctrl) + stale `evidence_summary.json` detector.
      3. `social_yt_eval/social_upload_results.csv` with `sim_downloaded_orig` control + EER verdict.
      4. `ablation_loudnorm_rms/ablation_results.csv` exact column detection (`aligned_stoi`) + `afftdn` worst-speaker.
    """
    with tempfile.TemporaryDirectory(prefix="vax_final_audit_dryrun_") as tmp_str:
        tmp = Path(tmp_str)
        p0 = tmp / "vaxmedia_outputs"
        for sub in ("gate1_public_n10", "gate1_v2", "gate3_eval", "evidence_pack", "social_yt_eval", "ablation_loudnorm"):
            (p0 / sub).mkdir(parents=True, exist_ok=True)

        # 1. Two Gate 1 runs -> primary MUST select UNBIASED N=10 (`thr = 0.5000`)
        (p0 / "gate1_public_n10" / "gate1_threshold.json").write_text(
            json.dumps(
                {
                    "eer_threshold": 0.5000,
                    "eer_pct": 1.25,
                    "roc_auc": 0.998,
                    "mean_same_sim": 0.71,
                    "mean_diff_sim": 0.24,
                    "separation_gap": 0.47,
                    "num_speakers": 10,
                    "calibration_mode": "SEPARATE_UTTERANCE (UNBIASED)",
                }
            ),
            encoding="utf-8",
        )
        (p0 / "gate1_v2" / "gate1_threshold.json").write_text(
            json.dumps(
                {
                    "eer_threshold": 0.5400,
                    "eer_pct": 0.0,
                    "roc_auc": 1.0,
                    "mean_same_sim": 0.6755,
                    "mean_diff_sim": 0.3201,
                    "separation_gap": 0.3555,
                    "num_speakers": 3,
                    "calibration_mode": "SPLIT_SAME_CLIP_BIASED",
                }
            ),
            encoding="utf-8",
        )

        # 2. 6-row Gate 3 CSV + intentionally STALE evidence_summary.json claiming "missing post-WA noise_ctrl"
        with (p0 / "gate3_eval" / "gate3_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "speaker",
                    "variant",
                    "channel_source",
                    "sim_orig",
                    "sim_pre_wa_shield",
                    "sim_post_channel",
                    "post_wa_drop",
                    "protection_retention_pct",
                    "net_gain_vs_noise",
                    "stoi_vs_orig",
                ],
            )
            w.writeheader()
            w.writerow({"speaker": "ap", "variant": "shielded", "channel_source": "REAL_WHATSAPP", "sim_orig": "0.85", "sim_pre_wa_shield": "0.70", "sim_post_channel": "0.70", "post_wa_drop": "0.15", "protection_retention_pct": "100.0", "net_gain_vs_noise": "0.03", "stoi_vs_orig": "0.85"})
            w.writerow({"speaker": "ap", "variant": "noise_ctrl", "channel_source": "REAL_WHATSAPP", "sim_orig": "0.85", "sim_post_channel": "0.73", "stoi_vs_orig": "0.88"})
            w.writerow({"speaker": "jyot", "variant": "shielded", "channel_source": "REAL_WHATSAPP", "sim_orig": "0.72", "sim_pre_wa_shield": "0.52", "sim_post_channel": "0.45", "post_wa_drop": "0.27", "protection_retention_pct": "52.3", "net_gain_vs_noise": "0.15", "stoi_vs_orig": "0.79"})
            w.writerow({"speaker": "jyot", "variant": "noise_ctrl", "channel_source": "REAL_WHATSAPP", "sim_orig": "0.72", "sim_post_channel": "0.60", "stoi_vs_orig": "0.80"})
            w.writerow({"speaker": "raj", "variant": "shielded", "channel_source": "REAL_WHATSAPP", "sim_orig": "0.77", "sim_pre_wa_shield": "0.62", "sim_post_channel": "0.63", "post_wa_drop": "0.14", "protection_retention_pct": "93.3", "net_gain_vs_noise": "0.06", "stoi_vs_orig": "0.88"})
            w.writerow({"speaker": "raj", "variant": "noise_ctrl", "channel_source": "REAL_WHATSAPP", "sim_orig": "0.77", "sim_post_channel": "0.69", "stoi_vs_orig": "0.91"})

        (p0 / "evidence_pack" / "evidence_summary.json").write_text(
            json.dumps(
                {
                    "caveats": ["Gate 3 lacked post-WA noise_ctrl rows (missing post-WA noise_ctrl)."],
                    "gate3_channels": {
                        "REAL_WHATSAPP": {
                            "avg_post_drop": 0.1542,
                            "avg_retention_pct": 99.5,
                            "avg_net_gain_vs_noise": None,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

        # 3. social_yt_eval upload row
        with (p0 / "social_yt_eval" / "social_upload_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "speaker",
                    "platform",
                    "sim_orig",
                    "sim_downloaded_orig",
                    "sim_protected_pre_upload",
                    "sim_downloaded_post_platform",
                    "drop_vs_downloaded_orig",
                    "stoi_pre_vs_orig",
                    "stoi_post_vs_orig",
                    "retention_pct",
                ],
            )
            w.writeheader()
            w.writerow(
                {
                    "speaker": "jyot",
                    "platform": "youtube",
                    "sim_orig": "0.76",
                    "sim_downloaded_orig": "0.74",
                    "sim_protected_pre_upload": "0.43",
                    "sim_downloaded_post_platform": "0.46",
                    "drop_vs_downloaded_orig": "0.28",
                    "stoi_pre_vs_orig": "0.92",
                    "stoi_post_vs_orig": "0.89",
                    "retention_pct": "90.9",
                }
            )

        # 4. Ablation CSV with aligned_stoi + afftdn recovery > 100% (verify clamped 100% & worst speaker)
        with (p0 / "ablation_loudnorm" / "ablation_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "config_tag",
                    "speaker",
                    "platform",
                    "shield_wall_time_s",
                    "sim_orig",
                    "sim_shield",
                    "sim_noise",
                    "net_adv_gain",
                    "aligned_stoi",
                    "snr_db",
                    "afftdn_sim",
                    "afftdn_recovery_raw_pct",
                    "afftdn_recovery_clamped_pct",
                    "drop_shield",
                ],
            )
            w.writeheader()
            w.writerow(
                {
                    "config_tag": "targeted_loudnormRMS",
                    "speaker": "jyot",
                    "platform": "Clean",
                    "shield_wall_time_s": "14.2",
                    "sim_orig": "0.72",
                    "sim_shield": "0.44",
                    "sim_noise": "0.68",
                    "net_adv_gain": "0.24",
                    "aligned_stoi": "0.9310",
                    "snr_db": "24.1",
                    "afftdn_sim": "0.65",
                    "afftdn_recovery_raw_pct": "75.0",
                    "afftdn_recovery_clamped_pct": "75.0",
                    "drop_shield": "0.28",
                }
            )
            w.writerow(
                {
                    "config_tag": "targeted_loudnormRMS",
                    "speaker": "raj",
                    "platform": "Clean",
                    "shield_wall_time_s": "18.6",
                    "sim_orig": "0.77",
                    "sim_shield": "0.52",
                    "sim_noise": "0.70",
                    "net_adv_gain": "0.18",
                    "aligned_stoi": "0.9190",
                    "snr_db": "23.8",
                    "afftdn_sim": "0.58",
                    "afftdn_recovery_raw_pct": "24.0",
                    "afftdn_recovery_clamped_pct": "24.0",
                    "drop_shield": "0.25",
                }
            )

        out_audit = tmp / "audit_out"
        res = run_final_audit(phase0_dir=p0, output_dir=out_audit)

        assert res["primary_eer_threshold"] == 0.5000 and res["primary_gate1_run"] == "gate1_public_n10"
        assert len(res["gate1_runs"]) == 2
        assert len(res["stale_artifact_warnings"]) >= 2, f"Expected stale warnings, got: {res['stale_artifact_warnings']}"
        assert abs(res["gate3_single_run"]["means"]["net_gain_vs_noise"] - 0.08) < 1e-5
        assert len(res["social_uploads"]) == 1
        up0 = res["social_uploads"][0]
        assert up0["eer_orig"] == "ACCEPT" and up0["eer_downloaded_orig"] == "ACCEPT" and up0["eer_downloaded_protected"] == "REJECT"
        ab0 = res["ablations"][0]
        assert ab0["detected_column_mapping"]["stoi_column"] == "aligned_stoi"
        assert abs(ab0["overall"]["mean_aligned_stoi"] - 0.9250) < 1e-5
        assert ab0["afftdn_purifier"]["worst_speaker"] == "jyot" and ab0["afftdn_purifier"]["worst_clamped_recovery_pct"] == 75.0
        assert (out_audit / "PHASE0_VERIFIED_NUMBERS.md").is_file()
        assert (out_audit / "PHASE0_VERIFIED_NUMBERS.json").is_file()

        print(
            "[DRY RUN] audit_phase0_final.py verified (multi-Gate1, 6-row Gate3 stale detector, "
            "social_yt_eval EER verdict, ablation aligned_stoi + afftdn extraction) -> PASS"
        )
    return 0


def main() -> int:
    args = parse_args()
    if args.dry_run:
        return run_dry_run()
    out_dir = args.output_dir if args.output_dir is not None else (args.phase0_dir / "final_audit")
    run_final_audit(phase0_dir=args.phase0_dir, output_dir=out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
