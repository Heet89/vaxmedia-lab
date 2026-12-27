#!/usr/bin/env python3
"""
Phase 0 — Clone Accept / Reject Rate Scorer (`phase0/score_rejection_rate.py`).

Pure Python stdlib utility that converts continuous held-out ECAPA-TDNN cosine similarities
across Phase 0 benchmark CSVs (`social_v2`, `social_targeted`, single-run `gate3_eval`/`gate3`,
and optional `social_upload`) into binary verifier decisions (`ACCEPT >= thr` vs. `REJECT < thr`)
using the calibrated EER threshold from `phase0/gate1_calibrate.py` (`gate1_threshold.json`).

Strict Honesty Invariants (`AGENTS.md`):
  - Pure Python stdlib only (zero new pip packages).
  - Never invents or hardcodes a fallback EER threshold: if `gate1_threshold.json` is missing
    or uncalibrated (`eer_threshold` is null / dry-run), writes an explicit `PENDING` report.
  - Uses deterministic single-run Gate 3 selection (`has_noise_ctrl` > newest `mtime`) so rows
    from separate `gate3*/` runs are never mixed.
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
        help="Root Phase 0 outputs directory containing gate1/, social_v2/, social_targeted/, gate3_eval/, social_upload/.",
    )
    parser.add_argument(
        "--threshold_json",
        type=Path,
        default=None,
        help="Optional explicit path to gate1_threshold.json (default: auto-search <phase0_dir>/gate1*/gate1_threshold.json).",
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
        help="Verify PENDING behavior when threshold JSON is missing and exact accept/reject %% math on synthetic fixtures.",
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


def discover_threshold_json(phase0_dir: Path, explicit_json: Optional[Path]) -> Tuple[Optional[Path], Optional[Dict[str, Any]], str]:
    """
    Locate and validate `gate1_threshold.json` matching `phase0/gate1_calibrate.py`'s exact schema.
    Returns `(chosen_path, payload, status_reason)`.
    """
    candidates: List[Path] = []
    if explicit_json is not None:
        if not explicit_json.is_file():
            return None, None, f"Explicit --threshold_json not found: {explicit_json}"
        candidates.append(explicit_json)
    elif phase0_dir.exists():
        direct = phase0_dir / "gate1_threshold.json"
        if direct.is_file():
            candidates.append(direct)
        for sub in sorted(phase0_dir.glob("gate1*")):
            if sub.is_dir():
                cand = sub / "gate1_threshold.json"
                if cand.is_file() and cand not in candidates:
                    candidates.append(cand)

    if not candidates:
        return None, None, "PENDING — No gate1_threshold.json found (run phase0/gate1_calibrate.py on multi-utterance speaker pairs)."

    valid_ranked: List[Tuple[int, float, Path, Dict[str, Any]]] = []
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
        valid_ranked.append((is_unbiased, os.path.getmtime(cand), cand, raw))

    if not valid_ranked:
        return (
            candidates[0],
            None,
            "PENDING — gate1_threshold.json contains no calibrated numeric eer_threshold (dry-run placeholder only).",
        )

    valid_ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, _, best_p, best_payload = valid_ranked[0]
    return best_p, best_payload, "CALIBRATED"


def select_single_gate3_csv(phase0_dir: Path) -> Optional[Path]:
    """Single-run Gate 3 selector: REAL_WHATSAPP > SIMULATED_OPUS, has_noise_ctrl > newest mtime."""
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
        real_rows = [r for r in rows if str(r.get("channel_source", "")).strip().upper() == "REAL_WHATSAPP"]
        t_rows = real_rows if real_rows else rows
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

    if scored_real:
        scored_real.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        return scored_real[0][3]

    if sim_cand.is_file():
        s_rows = [r for r in _read_csv(sim_cand) if _to_float(r.get("sim_post_channel")) is not None]
        if s_rows:
            has_s_noise = any(
                str(r.get("variant", "")).strip().lower() == "noise_ctrl"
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


def score_social_csv(csv_path: Path, suite_name: str, thr: float) -> Optional[Dict[str, Any]]:
    rows = [r for r in _read_csv(csv_path) if _to_float(r.get("sim_shield")) is not None]
    if not rows:
        return None
    by_plat: Dict[str, List[Tuple[Optional[float], Optional[float], Optional[float]]]] = {}
    all_recs: List[Tuple[Optional[float], Optional[float], Optional[float]]] = []
    for r in rows:
        plat = str(r.get("platform", "Clean")).strip() or "Clean"
        trip = (
            _to_float(r.get("sim_orig")),
            _to_float(r.get("sim_shield")),
            _to_float(r.get("sim_noise_ctrl")),
        )
        by_plat.setdefault(plat, []).append(trip)
        all_recs.append(trip)

    return {
        "suite": suite_name,
        "csv_path": str(csv_path),
        "overall": _score_triplets(all_recs, thr),
        "by_platform": {plat: _score_triplets(trips, thr) for plat, trips in by_plat.items()},
    }


def score_gate3_csv(csv_path: Path, thr: float) -> Optional[Dict[str, Any]]:
    rows = [r for r in _read_csv(csv_path) if _to_float(r.get("sim_post_channel")) is not None]
    if not rows:
        return None

    noise_lookup: Dict[Tuple[str, str], float] = {}
    for r in rows:
        if str(r.get("variant", "")).strip().lower() == "noise_ctrl":
            spk = str(r.get("speaker", "")).strip().lower()
            ch = str(r.get("channel_source", "UNKNOWN")).strip()
            sc = _to_float(r.get("sim_post_channel"))
            if spk and sc is not None:
                noise_lookup[(spk, ch)] = sc

    by_ch: Dict[str, List[Tuple[Optional[float], Optional[float], Optional[float]]]] = {}
    all_recs: List[Tuple[Optional[float], Optional[float], Optional[float]]] = []
    for r in rows:
        if str(r.get("variant", "shielded")).strip().lower() != "shielded":
            continue
        spk = str(r.get("speaker", "")).strip().lower()
        ch = str(r.get("channel_source", "UNKNOWN")).strip()
        trip = (
            _to_float(r.get("sim_orig")),
            _to_float(r.get("sim_post_channel")),
            noise_lookup.get((spk, ch)),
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


def score_social_upload_csv(csv_path: Path, thr: float) -> Optional[Dict[str, Any]]:
    rows = [r for r in _read_csv(csv_path) if _to_float(r.get("sim_downloaded_post_platform")) is not None]
    if not rows:
        return None

    by_plat: Dict[str, List[Tuple[Optional[float], Optional[float], Optional[float]]]] = {}
    all_recs: List[Tuple[Optional[float], Optional[float], Optional[float]]] = []
    for r in rows:
        plat = str(r.get("platform", "other")).strip() or "other"
        trip = (
            _to_float(r.get("sim_orig")),
            _to_float(r.get("sim_downloaded_post_platform")),
            None,
        )
        by_plat.setdefault(plat, []).append(trip)
        all_recs.append(trip)

    return {
        "suite": "social_upload_real",
        "csv_path": str(csv_path),
        "overall": _score_triplets(all_recs, thr),
        "by_platform": {plat: _score_triplets(trips, thr) for plat, trips in sorted(by_plat.items())},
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

    for up_rel in ("social_upload/social_upload_results.csv", "social_upload_results.csv"):
        up_p = phase0_dir / up_rel
        if up_p.is_file():
            up_scored = score_social_upload_csv(up_p, thr)
            if up_scored is not None:
                suites["social_upload_real"] = up_scored
            break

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
    md_lines.append("")

    md_out = output_dir / "rejection_rate_summary.md"
    js_out = output_dir / "rejection_rate_summary.json"
    md_out.write_text("\n".join(md_lines), encoding="utf-8", newline="\n")
    js_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"[Rejection Audit] Scored {len(suites)} suite(s) @ EER={thr:.4f} -> {md_out.resolve()}")
    return summary


def run_dry_run() -> int:
    """Verify PENDING fallback when threshold JSON is absent AND exact % math when calibrated."""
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

        # 2. Synthetic calibrated threshold = 0.5000 + multi-suite CSVs
        for d in ("gate1", "social_v2", "gate3_eval", "social_upload"):
            (p0 / d).mkdir(parents=True, exist_ok=True)

        (p0 / "gate1" / "gate1_threshold.json").write_text(
            json.dumps(
                {
                    "eer_threshold": 0.5000,
                    "calibration_mode": "SEPARATE_UTTERANCE (UNBIASED)",
                    "num_speakers": 3,
                }
            ),
            encoding="utf-8",
        )

        # social_v2: 3 clips -> orig [0.85, 0.72, 0.77] (3/3 >= 0.50 = 100.0% accept),
        # shield [0.45, 0.53, 0.48] (2/3 < 0.50 = 66.67% reject), noise [0.60, 0.49, 0.70] (1/3 < 0.50 = 33.33% reject)
        with (p0 / "social_v2" / "social_v2_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["speaker", "platform", "sim_orig", "sim_shield", "sim_noise_ctrl"])
            w.writeheader()
            w.writerow({"speaker": "ap", "platform": "Clean", "sim_orig": "0.85", "sim_shield": "0.45", "sim_noise_ctrl": "0.60"})
            w.writerow({"speaker": "jyot", "platform": "Clean", "sim_orig": "0.72", "sim_shield": "0.53", "sim_noise_ctrl": "0.49"})
            w.writerow({"speaker": "raj", "platform": "Clean", "sim_orig": "0.77", "sim_shield": "0.48", "sim_noise_ctrl": "0.70"})

        # gate3_eval: 2 speakers with shielded + noise_ctrl
        with (p0 / "gate3_eval" / "gate3_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["speaker", "variant", "channel_source", "sim_orig", "sim_post_channel"])
            w.writeheader()
            w.writerow({"speaker": "jyot", "variant": "shielded", "channel_source": "REAL_WHATSAPP", "sim_orig": "0.72", "sim_post_channel": "0.45"})
            w.writerow({"speaker": "jyot", "variant": "noise_ctrl", "channel_source": "REAL_WHATSAPP", "sim_orig": "0.72", "sim_post_channel": "0.61"})
            w.writerow({"speaker": "raj", "variant": "shielded", "channel_source": "REAL_WHATSAPP", "sim_orig": "0.77", "sim_post_channel": "0.49"})
            w.writerow({"speaker": "raj", "variant": "noise_ctrl", "channel_source": "REAL_WHATSAPP", "sim_orig": "0.77", "sim_post_channel": "0.55"})

        # social_upload: 1 YouTube upload row
        with (p0 / "social_upload" / "social_upload_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["platform", "sim_orig", "sim_protected_pre_upload", "sim_downloaded_post_platform"],
            )
            w.writeheader()
            w.writerow({"platform": "youtube", "sim_orig": "0.75", "sim_protected_pre_upload": "0.42", "sim_downloaded_post_platform": "0.46"})

        res_sc = evaluate_rejection_rates(phase0_dir=p0, threshold_json=None, output_dir=out_scored)
        assert res_sc["status"] == "SCORED"
        sv2_ov = res_sc["suites"]["social_v2"]["overall"]
        assert abs(sv2_ov["unprotected_accept_rate_pct"] - 100.0) < 1e-6
        assert abs(sv2_ov["shielded_reject_rate_pct"] - 66.67) < 1e-6
        assert abs(sv2_ov["noise_ctrl_reject_rate_pct"] - 33.33) < 1e-6
        g3_ov = res_sc["suites"]["gate3_whatsapp"]["overall"]
        assert abs(g3_ov["shielded_reject_rate_pct"] - 100.0) < 1e-6
        assert abs(g3_ov["noise_ctrl_reject_rate_pct"] - 0.0) < 1e-6
        up_ov = res_sc["suites"]["social_upload_real"]["overall"]
        assert abs(up_ov["shielded_reject_rate_pct"] - 100.0) < 1e-6
        print("[DRY RUN] score_rejection_rate.py verified (PENDING guard + multi-suite EER accept/reject math) -> PASS")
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
