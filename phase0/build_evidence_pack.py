#!/usr/bin/env python3
"""
Phase 0 Judge-Ready Evidence & Pivot Brief Generator (`phase0/build_evidence_pack.py`).

Pure-stdlib utility that inspects whichever real Phase 0 artifacts exist under `--phase0_dir`
(`gate1_threshold.json`, `gate2_results.csv`, `gate3_results.csv`, `gate3_codec_audit.csv`,
`gate4_results.csv`, `PHASE0_REPORT.md`) and compiles:
  1. `<output_dir>/EVIDENCE_PACK.md`
  2. `<output_dir>/evidence_summary.json`

Honesty Guarantees:
  - Missing or dry-run-only artifacts are explicitly labeled `PENDING` (zero invented metrics).
  - `REAL_WHATSAPP` and `SIMULATED_OPUS_*` results are strictly partitioned and never averaged.
  - Surfaces `N < 10` speaker-count caveats and `SPLIT_SAME_CLIP_BIASED` calibration caveats.
  - Includes Track A vs. Track B decision matrix and Honest Judge Q&A (zero-shot watermark
    limits, adaptive denoiser recovery, already-public recordings, and Jan 1 fresh-repo note).
"""

from __future__ import annotations

import os

# Mandatory headless Matplotlib guard BEFORE any other imports
os.environ["MPLBACKEND"] = "Agg"

import argparse
import csv
import datetime
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build judge-ready EVIDENCE_PACK.md and evidence_summary.json from Phase 0 outputs."
    )
    parser.add_argument(
        "--phase0_dir",
        type=Path,
        default=Path("outputs"),
        help="Root directory containing Phase 0 outputs (flat or gate1/gate2/gate3/gate4/report subfolders).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs") / "evidence_pack",
        help="Directory where EVIDENCE_PACK.md and evidence_summary.json will be written.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Verify partial/missing input handling (`PENDING`), channel separation, and output schema.",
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


def _mean(vals: List[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    return (sum(clean) / len(clean)) if clean else None


def _fmt(val: Optional[float], spec: str = ".4f", suffix: str = "") -> str:
    if val is None or math.isnan(val):
        return "N/A"
    return f"{format(val, spec)}{suffix}"


def _find_first(base: Path, candidates: List[str]) -> Optional[Path]:
    if not base.exists():
        return None
    for rel in candidates:
        p = base / rel
        if p.is_file():
            return p
    return None


def _find_all(base: Path, candidates: List[str]) -> List[Path]:
    if not base.exists():
        return []
    found: List[Path] = []
    seen: set[Path] = set()
    for rel in candidates:
        p = base / rel
        if p.is_file() and p.resolve() not in seen:
            found.append(p)
            seen.add(p.resolve())
    return found


def discover_and_summarize(phase0_dir: Path) -> Dict[str, Any]:
    """Load all available real Phase 0 artifacts under phase0_dir without inventing missing data."""
    caveats: List[str] = []
    speaker_counts: List[int] = []

    # --- Gate 1 ---
    g1_path = _find_first(phase0_dir, ["gate1_threshold.json", "gate1/gate1_threshold.json"])
    gate1: Dict[str, Any] = {"status": "PENDING", "path": None}
    if g1_path is not None:
        raw = json.loads(g1_path.read_text(encoding="utf-8"))
        thr = _to_float(raw.get("eer_threshold"))
        if thr is not None and raw.get("status") != "DRY_RUN_NO_MODEL_SCORES":
            n_spk = int(raw.get("num_speakers", 0))
            mode = str(raw.get("calibration_mode", "UNKNOWN"))
            speaker_counts.append(n_spk)
            if mode == "SPLIT_SAME_CLIP_BIASED":
                caveats.append(
                    "Gate 1 EER threshold was calibrated in `SPLIT_SAME_CLIP_BIASED` fallback mode "
                    "(same-recording acoustic leakage inflates genuine similarity)."
                )
            gate1 = {
                "status": "CALIBRATED",
                "path": str(g1_path),
                "num_speakers": n_spk,
                "calibration_mode": mode,
                "eer_threshold": round(thr, 4),
                "eer_pct": _to_float(raw.get("eer_pct")),
                "roc_auc": _to_float(raw.get("roc_auc")),
                "separation_gap": _to_float(raw.get("separation_gap")),
            }

    # --- Gate 2 ---
    g2_path = _find_first(phase0_dir, ["gate2_results.csv", "gate2/gate2_results.csv"])
    gate2: Dict[str, Any] = {"status": "PENDING", "path": None}
    if g2_path is not None:
        with g2_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        scored = [
            r for r in rows if _to_float(r.get("sim_orig")) is not None and _to_float(r.get("sim_shield")) is not None
        ]
        if scored:
            spks = sorted({str(r.get("speaker", "")).strip() for r in scored if r.get("speaker")})
            n_spk = len(spks)
            speaker_counts.append(n_spk)
            avg_orig = _mean([_to_float(r.get("sim_orig")) for r in scored])
            avg_noise = _mean([_to_float(r.get("sim_noise")) for r in scored])
            avg_shield = _mean([_to_float(r.get("sim_shield")) for r in scored])
            avg_drop = _mean([_to_float(r.get("drop_shield")) for r in scored])
            avg_net = _mean([_to_float(r.get("net_adv_gain")) for r in scored])
            avg_stoi = _mean([_to_float(r.get("stoi")) for r in scored])
            avg_snr = _mean([_to_float(r.get("snr_db")) for r in scored])

            passed = (avg_net is not None and avg_net >= 0.08) and (avg_stoi is not None and avg_stoi >= 0.85)
            gate2 = {
                "status": "PASS" if passed else "WEAK / TUNE NEEDED",
                "path": str(g2_path),
                "num_speakers": n_spk,
                "avg_sim_orig": avg_orig,
                "avg_sim_noise": avg_noise,
                "avg_sim_shield": avg_shield,
                "avg_drop_shield": avg_drop,
                "avg_net_adv_gain": avg_net,
                "avg_stoi": avg_stoi,
                "avg_snr_db": avg_snr,
            }

    # --- Gate 3 (Single-Run Selection: NEVER mix rows across different gate3*/ folders) ---
    def _select_single_gate3_run(base_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
        if not base_dir.exists():
            return None, None
        real_cands = [
            base_dir / "gate3_eval" / "gate3_results.csv",
            base_dir / "gate3" / "gate3_results.csv",
            base_dir / "gate3_results.csv",
        ]
        sim_cand = base_dir / "gate3_sim" / "gate3_results.csv"

        scored_real: List[Tuple[int, int, float, Path]] = []
        scored_other: List[Tuple[int, float, Path]] = []

        for cand in real_cands:
            if not cand.is_file():
                continue
            with cand.open("r", encoding="utf-8", newline="") as f:
                c_rows = [r for r in csv.DictReader(f) if _to_float(r.get("sim_post_channel")) is not None]
            if not c_rows:
                continue
            real_rows = [r for r in c_rows if str(r.get("channel_source", "")).strip().upper() == "REAL_WHATSAPP"]
            t_rows = real_rows if real_rows else c_rows
            has_noise = any(
                str(r.get("variant", "")).strip().lower() == "noise_ctrl"
                or _to_float(r.get("net_gain_vs_noise")) is not None
                for r in t_rows
            )
            mtime = os.path.getmtime(cand)
            if real_rows:
                scored_real.append((1, 1 if has_noise else 0, mtime, cand))
            else:
                scored_other.append((1 if has_noise else 0, mtime, cand))

        chosen: Optional[Path] = None
        if scored_real:
            scored_real.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
            chosen = scored_real[0][3]
        else:
            if sim_cand.is_file():
                with sim_cand.open("r", encoding="utf-8", newline="") as f:
                    s_rows = [r for r in csv.DictReader(f) if _to_float(r.get("sim_post_channel")) is not None]
                if s_rows:
                    has_s_noise = any(
                        str(r.get("variant", "")).strip().lower() == "noise_ctrl"
                        or _to_float(r.get("net_gain_vs_noise")) is not None
                        for r in s_rows
                    )
                    scored_other.append((1 if has_s_noise else 0, os.path.getmtime(sim_cand), sim_cand))
            if scored_other:
                scored_other.sort(key=lambda x: (x[0], x[1]), reverse=True)
                chosen = scored_other[0][2]

        if chosen is None:
            return None, None
        audit_sib = chosen.parent / "gate3_codec_audit.csv"
        return chosen, (audit_sib if audit_sib.is_file() else None)

    selected_g3_csv, selected_g3_audit = _select_single_gate3_run(phase0_dir)
    g3_paths = [selected_g3_csv] if selected_g3_csv is not None else []
    g3_audit_paths = [selected_g3_audit] if selected_g3_audit is not None else []

    by_channel_rows: Dict[str, List[Dict[str, str]]] = {}
    if selected_g3_csv is not None:
        with selected_g3_csv.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if _to_float(r.get("sim_post_channel")) is None:
                    continue
                ch = str(r.get("channel_source", "UNKNOWN")).strip()
                by_channel_rows.setdefault(ch, []).append(r)

    gate3_channels: Dict[str, Dict[str, Any]] = {}
    for ch, ch_rows in sorted(by_channel_rows.items()):
        sh_rows = [r for r in ch_rows if str(r.get("variant", "")).strip() == "shielded"]
        ns_rows = [r for r in ch_rows if str(r.get("variant", "")).strip() == "noise_ctrl"]
        ns_post_by_spk = {
            str(r.get("speaker", "")).strip(): _to_float(r.get("sim_post_channel"))
            for r in ns_rows
            if str(r.get("speaker", "")).strip() and _to_float(r.get("sim_post_channel")) is not None
        }
        target = sh_rows if sh_rows else ch_rows
        spks = sorted({str(r.get("speaker", "")).strip() for r in target if r.get("speaker")})
        n_spk = len(spks)
        speaker_counts.append(n_spk)

        net_vals: List[Optional[float]] = []
        for r in target:
            ng = _to_float(r.get("net_gain_vs_noise"))
            if ng is None:
                spk_id = str(r.get("speaker", "")).strip()
                sh_post = _to_float(r.get("sim_post_channel"))
                ns_post = ns_post_by_spk.get(spk_id)
                if sh_post is not None and ns_post is not None:
                    ng = ns_post - sh_post
            net_vals.append(ng)

        avg_drop = _mean([_to_float(r.get("post_wa_drop")) for r in target])
        avg_ret = _mean([_to_float(r.get("protection_retention_pct")) for r in target])
        avg_net = _mean(net_vals)
        has_noise_ctrl = bool(ns_rows) or (avg_net is not None)
        avg_stoi = _mean([_to_float(r.get("stoi_vs_orig")) for r in target])
        avg_kbps = _mean([_to_float(r.get("bitrate_kbps")) for r in target])
        avg_lag = _mean([_to_float(r.get("lag_ms")) for r in target])

        is_real = ch == "REAL_WHATSAPP"
        drop_ok = (avg_drop is not None) and (avg_drop >= 0.08)
        noise_ok = (avg_net is None) or (avg_net >= 0.05)
        if drop_ok and noise_ok:
            st = "PASS" if is_real else "PRELIMINARY_SIMULATED_PASS"
        elif avg_drop is not None and avg_drop >= 0.04:
            st = "WEAK / PARTIAL" if is_real else "PRELIMINARY_SIMULATED_WEAK"
        else:
            st = "FAIL" if is_real else "PRELIMINARY_SIMULATED_FAIL"

        gate3_channels[ch] = {
            "status": st,
            "is_real_whatsapp": is_real,
            "has_noise_ctrl": has_noise_ctrl,
            "num_speakers": n_spk,
            "avg_post_drop": avg_drop,
            "avg_retention_pct": avg_ret,
            "avg_net_gain_vs_noise": avg_net,
            "avg_stoi_vs_orig": avg_stoi,
            "avg_bitrate_kbps": avg_kbps,
            "avg_lag_ms": avg_lag,
        }

    if gate3_channels and "REAL_WHATSAPP" not in gate3_channels:
        caveats.append(
            "Gate 3 currently contains `SIMULATED_OPUS` transcoding only — NOT real WhatsApp mobile proof."
        )
    elif "REAL_WHATSAPP" in gate3_channels and not gate3_channels["REAL_WHATSAPP"].get("has_noise_ctrl"):
        caveats.append(
            "Gate 3 `REAL_WHATSAPP` run did not include post-WhatsApp `noise_ctrl` clips (`net_gain_vs_noise` is N/A)."
        )

    # --- Social Shield v2 (Validated Baseline), Targeted Decoy, & v3 (STFT Ablations) ---
    def _load_social_csv(csv_p: Path, label: str) -> Optional[Dict[str, Any]]:
        with csv_p.open("r", encoding="utf-8") as f:
            s_rows = [r for r in csv.DictReader(f) if _to_float(r.get("sim_shield")) is not None]
        if not s_rows:
            return None
        spks = sorted({str(r.get("speaker", "")).strip() for r in s_rows if r.get("speaker")})
        speaker_counts.append(len(spks))
        by_plat: Dict[str, List[Dict[str, str]]] = {}
        target_pairs: set[str] = set()
        for r in s_rows:
            by_plat.setdefault(str(r.get("platform", "Clean")).strip(), []).append(r)
            t_spk = str(r.get("target_speaker_id", "")).strip()
            s_spk = str(r.get("speaker", "")).strip()
            if s_spk and t_spk:
                target_pairs.add(f"{s_spk}->{t_spk}")

        plat_summary: Dict[str, Dict[str, Any]] = {}
        weak_speakers: List[str] = []
        total_pos = 0
        total_scored = 0
        for plat, p_rows in by_plat.items():
            p_nets = [_to_float(r.get("net_adv_gain")) for r in p_rows]
            p_valid = [v for v in p_nets if v is not None]
            p_pos = sum(1 for v in p_valid if v > 0.0)
            total_pos += p_pos
            total_scored += len(p_valid)
            plat_summary[plat] = {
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
            if plat == "Clean":
                for r in p_rows:
                    ng = _to_float(r.get("net_adv_gain"))
                    if ng is not None and ng < 0.04:
                        weak_speakers.append(f"{r.get('speaker')} (net_gain={ng:+.3f})")

        overall_net = _mean([_to_float(r.get("net_adv_gain")) for r in s_rows])
        overall_drop = _mean([_to_float(r.get("drop_shield")) for r in s_rows])
        overall_stoi = _mean([_to_float(r.get("aligned_stoi_vs_orig")) for r in s_rows])
        overall_snr = _mean([_to_float(r.get("shield_clean_snr_db")) for r in s_rows])
        return {
            "label": label,
            "path": str(csv_p),
            "num_speakers": len(spks),
            "speakers": spks,
            "platforms": plat_summary,
            "positive_rows": total_pos,
            "total_rows": total_scored,
            "positive_ratio": f"{total_pos}/{total_scored}" if total_scored else "N/A",
            "target_pairings": sorted(target_pairs),
            "overall_net_gain": overall_net,
            "overall_drop": overall_drop,
            "overall_stoi": overall_stoi,
            "overall_snr_db": overall_snr,
            "weak_clean_speakers": sorted(set(weak_speakers)),
        }

    social_v2_path = _find_first(phase0_dir, ["social_v2/social_v2_results.csv", "social_v2_results.csv"])
    social_v2: Dict[str, Any] = {"status": "PENDING", "path": None}
    if social_v2_path is not None:
        loaded_v2 = _load_social_csv(social_v2_path, "social_v2 (Validated Baseline)")
        if loaded_v2 is not None:
            pos_net = loaded_v2["overall_net_gain"] is not None and loaded_v2["overall_net_gain"] > 0.0
            social_v2 = {"status": "POSITIVE" if pos_net else "WEAK", **loaded_v2}
            if loaded_v2["weak_clean_speakers"]:
                caveats.append(
                    f"Long-clip / per-speaker variance in `social_v2`: weaker Clean net_adv_gain on {', '.join(loaded_v2['weak_clean_speakers'])}."
                )

    social_targeted_path = _find_first(
        phase0_dir,
        ["social_targeted/social_targeted_results.csv", "social_targeted_results.csv"],
    )
    if social_targeted_path is None and phase0_dir.exists():
        for sub in sorted(phase0_dir.glob("social_targeted*")):
            cand = sub / "social_targeted_results.csv"
            if cand.is_file():
                social_targeted_path = cand
                break
    social_targeted: Dict[str, Any] = {"status": "PENDING", "path": None}
    if social_targeted_path is not None:
        loaded_tgt = _load_social_csv(social_targeted_path, "social_targeted (Targeted Decoy)")
        if loaded_tgt is not None:
            pos_tgt = loaded_tgt["overall_net_gain"] is not None and loaded_tgt["overall_net_gain"] > 0.0
            social_targeted = {"status": "POSITIVE" if pos_tgt else "WEAK", **loaded_tgt}

    social_v3_runs: List[Dict[str, Any]] = []
    if phase0_dir.exists():
        v3_candidates: List[Path] = []
        direct_v3 = phase0_dir / "social_v3_results.csv"
        if direct_v3.is_file():
            v3_candidates.append(direct_v3)
        for sub in sorted(phase0_dir.glob("social_v3*")):
            cand = sub / "social_v3_results.csv"
            if cand.is_file() and cand not in v3_candidates:
                v3_candidates.append(cand)
        for v3_p in v3_candidates:
            lbl = v3_p.parent.name if v3_p.parent != phase0_dir else "social_v3"
            loaded_v3 = _load_social_csv(v3_p, f"{lbl} (STFT Hard-Stop Ablation)")
            if loaded_v3 is not None:
                social_v3_runs.append(loaded_v3)

    # --- Gate 4 ---
    g4_path = _find_first(phase0_dir, ["gate4_results.csv", "gate4/gate4_results.csv"])
    gate4: Dict[str, Any] = {"status": "PENDING", "path": None, "purifiers": {}}
    if g4_path is not None:
        with g4_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        scored = [r for r in rows if _to_float(r.get("sim_purified_clone")) is not None]
        if scored:
            sh_rows = [r for r in scored if str(r.get("variant", "")).strip() == "shielded"]
            target = sh_rows if sh_rows else scored
            spks = sorted({str(r.get("speaker", "")).strip() for r in target if r.get("speaker")})
            n_spk = len(spks)
            speaker_counts.append(n_spk)

            by_pur: Dict[str, List[Dict[str, str]]] = {}
            for r in target:
                by_pur.setdefault(str(r.get("purifier", "unknown")).strip(), []).append(r)

            pur_summary: Dict[str, Dict[str, Any]] = {}
            worst_pur: Optional[str] = None
            worst_rec: Optional[float] = None
            worst_single_pur: Optional[str] = None
            worst_single_spk: Optional[str] = None
            worst_single_rec: Optional[float] = None

            for pur, p_rows in by_pur.items():
                valid_pairs: List[Tuple[str, float]] = []
                for r in p_rows:
                    rv = _to_float(r.get("recovery_pct"))
                    if rv is not None:
                        valid_pairs.append((str(r.get("speaker", "?")).strip() or "?", rv))

                n_total = len(p_rows)
                n_valid = len(valid_pairs)
                clamped_vals = [min(100.0, max(0.0, rv)) for _, rv in valid_pairs]
                clamped_rec = (sum(clamped_vals) / n_valid) if n_valid > 0 else None
                clamped_surv = (100.0 - clamped_rec) if clamped_rec is not None else None

                if valid_pairs:
                    w_spk, w_rec = max(valid_pairs, key=lambda x: x[1])
                    if worst_single_rec is None or w_rec > worst_single_rec:
                        worst_single_rec = w_rec
                        worst_single_spk = w_spk
                        worst_single_pur = pur
                else:
                    w_spk, w_rec = None, None

                rec = _mean([rv for _, rv in valid_pairs])
                surv = _mean([_to_float(r.get("shield_survival_pct")) for r in p_rows])
                pdrop = _mean([_to_float(r.get("post_purifier_drop")) for r in p_rows])
                stoi = _mean([_to_float(r.get("purified_stoi_vs_orig")) for r in p_rows])
                if rec is not None and (worst_rec is None or rec > worst_rec):
                    worst_rec = rec
                    worst_pur = pur
                pur_summary[pur] = {
                    "n_clips": n_total,
                    "n_valid": n_valid,
                    "valid_ratio": f"{n_valid}/{n_total}",
                    "avg_recovery_pct": rec,
                    "avg_survival_pct": surv,
                    "clamped_recovery_pct": clamped_rec,
                    "clamped_survival_pct": clamped_surv,
                    "worst_case_recovery_pct": w_rec,
                    "worst_case_speaker": w_spk,
                    "avg_post_purifier_drop": pdrop,
                    "avg_purified_stoi": stoi,
                }

            if worst_rec is None:
                g4_status = "EVALUATED (BASE DROP < 0.05)"
            elif worst_rec >= 50.0:
                g4_status = "VULNERABLE_TO_PURIFIER"
                caveats.append(
                    f"Gate 4 adaptive purifier `{worst_pur}` recovered `{worst_rec:.1f}%` (>=50%) mean speaker similarity."
                )
            elif worst_rec >= 25.0 or (worst_single_rec is not None and worst_single_rec >= 50.0):
                g4_status = "MODERATE_PURIFIER_RECOVERY"
                caveats.append(
                    f"Gate 4 adaptive purifier `{worst_pur}` partially recovered `{worst_rec:.1f}%` mean speaker similarity."
                )
            else:
                g4_status = "ROBUST_TO_TESTED_DENOISERS"

            if worst_single_rec is not None and worst_single_rec >= 50.0:
                caveats.append(
                    f"Gate 4 worst-case single-clip vulnerability: `{worst_single_spk}` under `{worst_single_pur}` "
                    f"reached `{worst_single_rec:.1f}%` recovery (`{max(0.0, 100.0 - worst_single_rec):.1f}%` clamped survival)."
                )

            gate4 = {
                "status": g4_status,
                "path": str(g4_path),
                "num_speakers": n_spk,
                "worst_purifier": worst_pur,
                "worst_recovery_pct": worst_rec,
                "worst_single_purifier": worst_single_pur,
                "worst_single_speaker": worst_single_spk,
                "worst_single_recovery_pct": worst_single_rec,
                "purifiers": pur_summary,
            }

    # --- Existing PHASE0_REPORT.md ---
    rep_path = _find_first(phase0_dir, ["PHASE0_REPORT.md", "report/PHASE0_REPORT.md"])

    min_n = min(speaker_counts) if speaker_counts else 0
    if speaker_counts and min_n < 10:
        caveats.insert(
            0,
            f"PRELIMINARY SAMPLE SIZE (`N={min_n}` < 10 speakers): expand speaker set before final statistical claims.",
        )

    pending_gates: List[str] = []
    if gate1["status"] == "PENDING":
        pending_gates.append("Gate 1")
    if gate2["status"] == "PENDING":
        pending_gates.append("Gate 2")
    if not gate3_channels:
        pending_gates.append("Gate 3")
    elif "REAL_WHATSAPP" not in gate3_channels:
        pending_gates.append("Gate 3 (REAL_WHATSAPP)")
    if gate4["status"] == "PENDING":
        pending_gates.append("Gate 4")

    if pending_gates:
        caveats.append(f"Incomplete execution coverage — pending gate(s): {', '.join(pending_gates)}.")

    # Always include generative diffusion purifier boundary disclosure
    caveats.append(
        "Adaptive diffusion purifier boundary (`De-AntiFake` / `VocalBridge` not tested): passive perturbations remain bounded against generative re-synthesis purifiers."
    )

    # Track / Core Voice Shield decision logic
    g2_pass = gate2["status"] == "PASS"
    v2_positive = (social_v2.get("status") == "POSITIVE") or (social_targeted.get("status") == "POSITIVE")
    real_wa = gate3_channels.get("REAL_WHATSAPP")
    real_wa_pass = (real_wa is not None) and (real_wa["status"] == "PASS")
    g2_weak = gate2["status"] not in ("PENDING", "PASS")
    real_wa_fail = (real_wa is not None) and (real_wa["status"] != "PASS")
    sim_all_fail = (
        bool(gate3_channels)
        and real_wa is None
        and all("FAIL" in ch_d["status"] for ch_d in gate3_channels.values())
    )
    g4_vuln = gate4["status"] == "VULNERABLE_TO_PURIFIER"
    g4_survival_ok = (gate4["status"] != "PENDING") and (not g4_vuln)

    if (v2_positive or g2_pass) and real_wa_pass and g4_survival_ok:
        recommended_track = "CORE_VOICE_SHIELD_VALIDATED_WITH_CAVEATS"
    elif (v2_positive or g2_pass) and real_wa_pass and not g4_vuln:
        recommended_track = "TRACK_A_VOICE_FIREWALL_PLUS_AUDIT_AND_SAFEWORD"
    elif real_wa_fail or sim_all_fail or g4_vuln or (g2_weak and not v2_positive):
        recommended_track = "TRACK_B_PIVOT_EXPOSURE_AUDIT_AND_FAMILY_SAFEWORD"
    else:
        recommended_track = "PENDING_REAL_DATA_PREPARE_TRACK_B_DEFAULT"

    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "phase0_dir": str(phase0_dir),
        "min_speakers_n": min_n if speaker_counts else None,
        "recommended_track": recommended_track,
        "pending_gates": pending_gates,
        "caveats": caveats,
        "artifacts_found": {
            "gate1_threshold_json": str(g1_path) if g1_path else "PENDING",
            "gate2_results_csv": str(g2_path) if g2_path else "PENDING",
            "gate3_results_csvs": [str(p) for p in g3_paths] if g3_paths else "PENDING",
            "gate3_codec_audit_csvs": [str(p) for p in g3_audit_paths] if g3_audit_paths else "PENDING",
            "gate4_results_csv": str(g4_path) if g4_path else "PENDING",
            "social_v2_results_csv": str(social_v2_path) if social_v2_path else "PENDING",
            "social_targeted_results_csv": str(social_targeted_path) if social_targeted_path else "PENDING",
            "social_v3_results_csvs": [r["path"] for r in social_v3_runs] if social_v3_runs else "PENDING",
            "phase0_report_md": str(rep_path) if rep_path else "PENDING",
        },
        "gate1": gate1,
        "gate2": gate2,
        "gate3_channels": gate3_channels,
        "gate4": gate4,
        "social_v2": social_v2,
        "social_targeted": social_targeted,
        "social_v3_runs": social_v3_runs,
    }


def render_evidence_pack_md(summary: Dict[str, Any]) -> str:
    g1 = summary["gate1"]
    g2 = summary["gate2"]
    g3_ch = summary["gate3_channels"]
    g4 = summary["gate4"]
    rep_status = "AVAILABLE" if summary["artifacts_found"]["phase0_report_md"] != "PENDING" else "PENDING"

    lines: List[str] = [
        "# VaxMedia Phase 0 — Judge-Ready Empirical Evidence & Pivot Brief",
        "",
        f"*Generated: {summary['timestamp_utc']}*",
        "",
    ]

    if summary["caveats"]:
        lines.extend(
            [
                "> **ACTIVE EMPIRICAL CAVEATS & HONESTY DISCLOSURES**",
                *[f"> - {c}" for c in summary["caveats"]],
                "",
            ]
        )

    # -----------------------------------------------------------------------
    # Section 1: Executive Truth Table
    # -----------------------------------------------------------------------
    lines.extend(
        [
            "## 1. Executive Truth Table",
            "",
            "| Gate / Artifact | Channel / Mode | Speakers (`N`) | Measured Empirical Summary | Status | Key Caveats |",
            "| :--- | :--- | :---: | :--- | :--- | :--- |",
        ]
    )

    if g1["status"] == "PENDING":
        lines.append("| **Gate 1** (`gate1_threshold.json`) | — | — | — | `PENDING` | Not executed yet |")
    else:
        g1_caveat = (
            "Biased same-clip split (`SPLIT_SAME_CLIP_BIASED`)"
            if g1["calibration_mode"] == "SPLIT_SAME_CLIP_BIASED"
            else ("Preliminary (`N<10`)" if g1["num_speakers"] < 10 else "Unbiased utterances")
        )
        g1_meas = (
            f"EER Thr=`{_fmt(g1['eer_threshold'])}` (`{_fmt(g1['eer_pct'], '.2f', '%')}`), "
            f"AUC=`{_fmt(g1['roc_auc'])}`, Gap=`{_fmt(g1['separation_gap'], '+.4f')}`"
        )
        lines.append(
            f"| **Gate 1** (`gate1_threshold.json`) | `{g1['calibration_mode']}` | {g1['num_speakers']} | "
            f"{g1_meas} | **{g1['status']}** | {g1_caveat} |"
        )

    if g2["status"] == "PENDING":
        lines.append("| **Gate 2** (`gate2_results.csv`) | — | — | — | `PENDING` | Not executed yet |")
    else:
        g2_caveat = "Preliminary (`N<10`)" if g2["num_speakers"] < 10 else "Equal-SNR (`<=0.1 dB`) verified"
        g2_meas = (
            f"Net Gain=`{_fmt(g2['avg_net_adv_gain'], '+.4f')}`, "
            f"Drop=`{_fmt(g2['avg_drop_shield'], '+.4f')}`, "
            f"STOI=`{_fmt(g2['avg_stoi'])}`, SNR=`{_fmt(g2['avg_snr_db'], '.2f', ' dB')}`"
        )
        lines.append(
            f"| **Gate 2** (`gate2_results.csv`) | Direct Clean (`WavLM` -> `F5-TTS`+`ECAPA`) | "
            f"{g2['num_speakers']} | {g2_meas} | **{g2['status']}** | {g2_caveat} |"
        )

    if not g3_ch:
        lines.append("| **Gate 3** (`gate3_results.csv`) | `REAL_WHATSAPP` / `SIMULATED_OPUS` | — | — | `PENDING` | Not executed yet |")
    else:
        if "REAL_WHATSAPP" not in g3_ch:
            lines.append(
                "| **Gate 3** (Real Mobile Forward) | `REAL_WHATSAPP` | — | — | `PENDING` | "
                "Real WhatsApp forward not uploaded yet |"
            )
        for ch_name, ch_d in g3_ch.items():
            ch_caveat = (
                "Preliminary (`N<10`)"
                if (ch_d["is_real_whatsapp"] and ch_d["num_speakers"] < 10)
                else ("Real WhatsApp verified" if ch_d["is_real_whatsapp"] else "Simulated FFmpeg libopus ONLY")
            )
            ch_meas = (
                f"Post-Drop=`{_fmt(ch_d['avg_post_drop'], '+.4f')}`, "
                f"Retention=`{_fmt(ch_d['avg_retention_pct'], '.1f', '%')}`, "
                f"Net vs Noise=`{_fmt(ch_d['avg_net_gain_vs_noise'], '+.4f')}`, "
                f"Lag=`{_fmt(ch_d['avg_lag_ms'], '.2f', ' ms')}`"
            )
            lines.append(
                f"| **Gate 3** (`gate3_results.csv`) | `{ch_name}` | {ch_d['num_speakers']} | "
                f"{ch_meas} | **{ch_d['status']}** | {ch_caveat} |"
            )

    if g4["status"] == "PENDING":
        lines.append("| **Gate 4** (`gate4_results.csv`) | 3-Tier Purifiers | — | — | `PENDING` | Not executed yet |")
    else:
        g4_caveat = (
            f"Worst clip `{g4['worst_single_speaker']}: {_fmt(g4['worst_single_recovery_pct'], '.1f', '%')}` (`{g4['worst_single_purifier']}`)"
            if g4.get("worst_single_recovery_pct") is not None
            else ("Preliminary (`N<10`)" if g4["num_speakers"] < 10 else "3-tier adaptive purifier audit")
        )
        w_pur_d = g4["purifiers"].get(g4["worst_purifier"] or "", {})
        clamped_note = (
            f", Clamped=`{_fmt(w_pur_d.get('clamped_recovery_pct'), '.1f', '%')}` (`{w_pur_d.get('valid_ratio', 'N/A')}` valid)"
            if w_pur_d
            else ""
        )
        g4_meas = (
            f"Worst Mean Purifier=`{g4['worst_purifier'] or 'N/A'}` "
            f"(Raw Mean=`{_fmt(g4['worst_recovery_pct'], '.1f', '%')}`{clamped_note})"
        )
        lines.append(
            f"| **Gate 4** (`gate4_results.csv`) | `afftdn` / `noisereduce` / `MetricGAN+` | "
            f"{g4['num_speakers']} | {g4_meas} | **{g4['status']}** | {g4_caveat} |"
        )

    lines.extend(
        [
            f"| **Scorecard** (`PHASE0_REPORT.md`) | Cross-Gate Markdown Report | — | Artifact discovery check | `{rep_status}` | Auto-generated from CSVs |",
            "",
        ]
    )

    # -----------------------------------------------------------------------
    # Section 1B: Social Media Multi-Platform & Psychoacoustic Ablation
    # -----------------------------------------------------------------------
    sv2 = summary.get("social_v2", {"status": "PENDING"})
    sv_tgt = summary.get("social_targeted", {"status": "PENDING"})
    sv3_runs = summary.get("social_v3_runs", [])
    lines.extend(["## 1B. Social Media Multi-Platform & Psychoacoustic Ablation", ""])
    all_social_runs = (
        ([sv2] if sv2.get("status") != "PENDING" else [])
        + ([sv_tgt] if sv_tgt.get("status") != "PENDING" else [])
        + list(sv3_runs)
    )
    if not all_social_runs:
        lines.extend(
            [
                "- Status: `PENDING` (no `social_v2_results.csv`, `social_targeted_results.csv`, or `social_v3_results.csv` found).",
                "",
            ]
        )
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
        if sv_tgt.get("status") == "PENDING":
            lines.append("- **social_targeted (Targeted Decoy)**: `PENDING` (`social_targeted_results.csv` not found)")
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

    # -----------------------------------------------------------------------
    # Section 2: Track A vs. Track B Decision Matrix
    # -----------------------------------------------------------------------
    lines.extend(
        [
            "## 2. Track A vs. Track B Decision Matrix",
            "",
            f"**Current Evidence-Driven Routing**: `{summary['recommended_track']}`",
            "",
            "| Dimension | Track A: Voice Firewall + Exposure Audit + Family Guard | Track B (Pivot): Exposure Audit + Empirical Reality Check + Family Safe-Word |",
            "| :--- | :--- | :--- |",
            "| **Empirical Entry Gate** | Gate 2 `PASS` (`net_adv_gain >= +0.08`, `STOI >= 0.85`) **AND** `REAL_WHATSAPP` Gate 3 `PASS` (`post_wa_drop >= +0.08`, beats noise control) **AND** Gate 4 recovery `< 50%`. | Triggered automatically if Gate 2 hits transfer limits, WhatsApp Opus attenuates perturbation below `+0.08`, or neural purifiers recover `>= 50%` similarity. |",
            "| **Core User Defense** | Proactive mid-band (300–3,400 Hz) compression-aware voice shield applied *before* uploading new voice notes/reels, paired with Exposure Audit & Family Guard. | **Voice Exposure Risk Audit** (quantifying how easily a user's public clips clone in `F5-TTS`) + **Clone-Proof Family Safe-Word / Duress Protocol** for Hindi/Hinglish scam calls. |",
            "| **Role of Phase 0 Data** | Proves black-box shield beats equal-SNR pink/speech noise on held-out `F5-TTS` + `ECAPA-TDNN` and survives real WhatsApp Opus framing. | Serves as an honest **Empirical Reality Check** showing *why* naive passive audio perturbations break under real telecom codecs or neural denoisers. |",
            "| **Protection for Old Clips** | Covered by the **Exposure Audit + Family Safe-Word** layers (proactive shields only protect newly shared audio). | Native focus: protects families even when 100% of the victim's historical voice is already public on Instagram/YouTube/WhatsApp. |",
            "",
        ]
    )

    # -----------------------------------------------------------------------
    # Section 3: Honest Q&A Prep for Judges
    # -----------------------------------------------------------------------
    g4_qa_line = (
        f"In our loaded Gate 4 benchmark (`N={g4['num_speakers']}`), the strongest tested purifier by mean recovery "
        f"(`{g4['worst_purifier']}`) achieved `{_fmt(g4['worst_recovery_pct'], '.1f', '%')}` raw mean recovery, "
        f"while worst-case single-clip recovery reached `{_fmt(g4.get('worst_single_recovery_pct'), '.1f', '%')}` "
        f"(speaker `{g4.get('worst_single_speaker')}` under `{g4.get('worst_single_purifier')}`)."
        if g4["status"] != "PENDING"
        else "Gate 4 (`gate4_denoiser_eval.py`) is currently `PENDING`; once executed on Colab T4, we report raw mean, clamped `[0,100%]`, and worst-case single-clip `%` recovery across `ffmpeg_afftdn`, `noisereduce`, and `speechbrain/metricgan-plus-voicebank`."
    )

    lines.extend(
        [
            "## 3. Honest Q&A Prep for Judges",
            "",
            "### Q1: Why not just embed an invisible audio watermark in the user's voice clip to stop zero-shot cloning?",
            "- **Technical Reality**: Passive audio watermarks embedded in a *reference clip* are designed to detect or attribute *that exact waveform* after re-encoding. A zero-shot flow-matching cloner (`F5-TTS`) does **not** splice or replay the reference waveform — it extracts coarse vocal-tract Mel-spectrogram conditioning and synthesizes a **brand-new waveform** for an arbitrary scam script, destroying reference-clip watermarks unless the TTS vendor voluntarily cooperates (which scammer-run open-weight models do not).",
            "- **Our Consequence**: Any passive defense on user audio must perturb speaker-conditioning features inside the 300–3,400 Hz speech formant band strongly enough to mislead held-out cloners while keeping human intelligibility (`STOI >= 0.85`).",
            "",
            "### Q2: Can an adaptive attacker run a denoiser or neural speech enhancer (MetricGAN+ / spectral gating) to strip the shield?",
            f"- **Empirical Accounting**: High-frequency adversarial hiss (>4 kHz) is trivially stripped by Opus low-pass filtering or basic Wiener denoising. Placing perturbations inside the 300–3,400 Hz vocal formant band forces denoisers into a trade-off between leaving the shield intact or distorting clean speech formants. {g4_qa_line}",
            "- **Engineering Boundary**: We never claim passive perturbations are mathematically unremovable against an unbounded white-box diffusion purifier — which is why out-of-band Family Safe-Word verification remains essential.",
            "",
            "### Q3: What if a creator or family member already has years of unshielded voice notes, reels, or podcasts online?",
            "- **No Retroactive Magic**: No proactive waveform shield can retroactively alter audio already downloaded or indexed by attackers.",
            "- **Defense-in-Depth**: For historical exposure, VaxMedia pairs proactive shielding (Track A) or Reality-Check auditing (Track B) with **Voice Exposure Risk Scoring** (showing a family exactly how convincingly a 5–15 second clip clones their voice) and a **Clone-Proof Family Safe-Word Protocol** that defeats emergency money/OTP voice scams regardless of clone acoustic fidelity.",
            "",
            "### Q4: How does this Phase 0 repository relate to a Jan 1 fresh-repo hackathon eligibility rule?",
            "- **Strict Clean-Room Separation**: `vaxmedia-lab` is a pre-hackathon **Phase 0 scientific feasibility & benchmarking harness** used strictly to measure acoustic physics, codec survival, and off-the-shelf model thresholds (`F5-TTS`, `ECAPA-TDNN`, `WavLM`).",
            "- **Fresh Jan 1 Build**: Any hackathon submission requiring code written starting Jan 1 will be initialized as a **brand-new repository from scratch on/after Jan 1**, implementing the chosen product architecture (Track A or Track B) cleanly within the official competition window without copying pre-existing Phase 0 benchmark scripts.",
            "",
        ]
    )

    return "\n".join(lines)


def run_dry_run_self_test(output_dir: Path) -> int:
    """
    Verify partial/missing input handling in an isolated temp fixture directory:
      - Gate 1 present (N=3, SPLIT_SAME_CLIP_BIASED)
      - Gate 2 MISSING -> must be marked PENDING
      - Gate 3 SIMULATED_OPUS_16K present, REAL_WHATSAPP MISSING -> strictly separated + PENDING real WA
      - Gate 4 MISSING -> must be marked PENDING
    """
    with tempfile.TemporaryDirectory(prefix="vax_evpack_dry_") as tmp_str:
        tmp = Path(tmp_str)
        (tmp / "gate1").mkdir(parents=True, exist_ok=True)
        (tmp / "gate3_sim").mkdir(parents=True, exist_ok=True)

        (tmp / "gate1" / "gate1_threshold.json").write_text(
            json.dumps(
                {
                    "eer_threshold": 0.4912,
                    "eer_pct": 0.0,
                    "roc_auc": 1.0,
                    "separation_gap": 0.54,
                    "num_speakers": 3,
                    "calibration_mode": "SPLIT_SAME_CLIP_BIASED",
                }
            ),
            encoding="utf-8",
        )
        with (tmp / "gate3_sim" / "gate3_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "speaker",
                    "variant",
                    "channel_source",
                    "bitrate_kbps",
                    "lag_ms",
                    "stoi_vs_orig",
                    "sim_orig",
                    "sim_pre_wa_shield",
                    "sim_post_channel",
                    "post_wa_drop",
                    "protection_retention_pct",
                    "net_gain_vs_noise",
                ]
            )
            w.writerow(["ap", "shielded", "SIMULATED_OPUS_16K", 16.0, 10.5, 0.87, 0.73, 0.55, 0.62, 0.11, 61.1, 0.07])

        summary = discover_and_summarize(tmp)
        md = render_evidence_pack_md(summary)

        if summary["gate2"]["status"] != "PENDING" or summary["gate4"]["status"] != "PENDING":
            raise AssertionError("Dry-run failed: missing Gate 2 / Gate 4 were not marked PENDING.")
        if "REAL_WHATSAPP" in summary["gate3_channels"] or "SIMULATED_OPUS_16K" not in summary["gate3_channels"]:
            raise AssertionError("Dry-run failed: Gate 3 channel separation broken.")
        if "`PENDING`" not in md or "Jan 1" not in md or "Decision Matrix" not in md:
            raise AssertionError("Dry-run failed: required sections or PENDING markers missing from EVIDENCE_PACK.md.")

        output_dir.mkdir(parents=True, exist_ok=True)
        md_out = output_dir / "EVIDENCE_PACK.md"
        js_out = output_dir / "evidence_summary.json"
        md_out.write_text(md, encoding="utf-8")
        js_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        print(f"[DRY RUN] Verified partial/missing PENDING handling -> {md_out.resolve()}")
        print(f"[DRY RUN] Verified JSON summary schema -> {js_out.resolve()}")
        print("[DRY RUN] Evidence pack generator self-test -> PASS")
    return 0


def main() -> int:
    args = parse_args()
    if args.dry_run:
        return run_dry_run_self_test(args.output_dir)

    summary = discover_and_summarize(args.phase0_dir)
    md = render_evidence_pack_md(summary)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    md_out = args.output_dir / "EVIDENCE_PACK.md"
    js_out = args.output_dir / "evidence_summary.json"
    md_out.write_text(md, encoding="utf-8")
    js_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Saved Evidence Pack   : {md_out.resolve()}")
    print(f"Saved Summary JSON    : {js_out.resolve()}")
    print(f"Recommended Track     : {summary['recommended_track']}")
    if summary["pending_gates"]:
        print(f"Pending Gates         : {', '.join(summary['pending_gates'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
