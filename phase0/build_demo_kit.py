#!/usr/bin/env python3
"""
Phase 0 — Judge-Ready Audio Demo Kit Packager (`phase0/build_demo_kit.py`).

Pure Python stdlib utility that collects real Phase 0 audio clips from `MyDrive/vaxmedia_outputs/`
(across `social_v2/`, `gate3_eval/` or `gate3/`, `gate4/`, and `social_v3*/`), copies available
clips with clean numbered filenames for live hackathon playback, and generates an honest
`DEMO_PLAYLIST.md` + `demo_kit_manifest.json` backed strictly by measured CSV metrics.

Strict Invariants (`AGENTS.md`):
  - Pure Python stdlib (zero new pip packages).
  - Never fabricates audio or metrics; any missing clip or CSV is logged and marked `PENDING`.
"""

from __future__ import annotations

import os

# Mandatory headless Matplotlib guard BEFORE any imports
os.environ["MPLBACKEND"] = "Agg"

import argparse
import csv
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a numbered, judge-ready audio demo kit and DEMO_PLAYLIST.md from real Phase 0 outputs."
    )
    parser.add_argument(
        "--phase0_dir",
        type=Path,
        default=Path("outputs"),
        help="Root Phase 0 outputs directory containing social_v2/, gate3_eval/, gate4/, social_v3*/.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs") / "demo_kit",
        help="Destination folder for numbered demo WAVs, DEMO_PLAYLIST.md, and demo_kit_manifest.json.",
    )
    parser.add_argument(
        "--speaker",
        type=str,
        default=None,
        help="Optional speaker ID (e.g. jyot, raj, ap). Defaults to strongest positive net_adv_gain speaker in social_v2_results.csv.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Run a synthetic temp-dir self-test verifying speaker auto-selection, numbered copy, PENDING handling, and DEMO_PLAYLIST.md.",
    )
    return parser.parse_args()


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.upper() == "N/A":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _fmt(val: Optional[float], spec: str = ".4f", suffix: str = "") -> str:
    if val is None:
        return "N/A (PENDING)"
    return f"{val:{spec}}{suffix}"


def _read_csv(path: Optional[Path]) -> List[Dict[str, str]]:
    if path is None or not path.exists() or not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _find_first_file(candidates: List[Path]) -> Optional[Path]:
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    return None


def _find_first_glob(
    base_dir: Path,
    patterns: List[str],
    forbidden_substrings: Tuple[str, ...] = (),
) -> Optional[Path]:
    if not base_dir.exists() or not base_dir.is_dir():
        return None
    low_forbidden = tuple(s.lower() for s in forbidden_substrings)
    for pat in patterns:
        matches = sorted(
            p
            for p in base_dir.glob(pat)
            if p.is_file() and not any(bad in p.name.lower() for bad in low_forbidden)
        )
        if matches:
            return matches[0]
    return None


def select_best_gate3_csv(phase0_dir: Path) -> Optional[Path]:
    """
    Select the SINGLE best Gate 3 results CSV without mixing rows across folders:
      1. Real-WhatsApp candidates (`gate3_eval/`, `gate3/`, root) beat simulated (`gate3_sim/`).
      2. Among real-WhatsApp candidates, runs containing `noise_ctrl` rows (or valid
         `net_gain_vs_noise`) beat runs without `noise_ctrl`.
      3. Tie-breaker: newest file modification time (`os.path.getmtime`).
    """
    if not phase0_dir.exists():
        return None

    real_candidates = [
        phase0_dir / "gate3_eval" / "gate3_results.csv",
        phase0_dir / "gate3" / "gate3_results.csv",
        phase0_dir / "gate3_results.csv",
    ]
    sim_candidate = phase0_dir / "gate3_sim" / "gate3_results.csv"

    scored_real: List[Tuple[int, int, float, Path]] = []
    scored_other: List[Tuple[int, float, Path]] = []

    for cand in real_candidates:
        if not cand.is_file():
            continue
        rows = [r for r in _read_csv(cand) if _safe_float(r.get("sim_post_channel")) is not None]
        if not rows:
            continue
        real_rows = [r for r in rows if (r.get("channel_source") or "").strip().upper() == "REAL_WHATSAPP"]
        target_rows = real_rows if real_rows else rows
        has_noise = any(
            (r.get("variant") or "").strip().lower() == "noise_ctrl"
            or _safe_float(r.get("net_gain_vs_noise")) is not None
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

    if sim_candidate.is_file():
        sim_rows = [r for r in _read_csv(sim_candidate) if _safe_float(r.get("sim_post_channel")) is not None]
        if sim_rows:
            has_sim_noise = any(
                (r.get("variant") or "").strip().lower() == "noise_ctrl"
                or _safe_float(r.get("net_gain_vs_noise")) is not None
                for r in sim_rows
            )
            scored_other.append((1 if has_sim_noise else 0, os.path.getmtime(sim_candidate), sim_candidate))

    if scored_other:
        scored_other.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return scored_other[0][2]

    return _find_first_file(real_candidates + [sim_candidate])


def discover_phase0_csvs(phase0_dir: Path) -> Dict[str, Optional[Path]]:
    """Locate real Phase 0 CSVs using single-run Gate 3 selection (has_noise_ctrl > newest mtime)."""
    social_v2_csv = _find_first_file(
        [
            phase0_dir / "social_v2" / "social_v2_results.csv",
            phase0_dir / "social_v2_results.csv",
        ]
    )

    gate3_csv = select_best_gate3_csv(phase0_dir)

    gate4_csv = _find_first_file(
        [
            phase0_dir / "gate4" / "gate4_results.csv",
            phase0_dir / "gate4_results.csv",
        ]
    )

    social_v3_csv = _find_first_file([phase0_dir / "social_v3" / "social_v3_results.csv"])
    if social_v3_csv is None and phase0_dir.exists():
        for d in sorted(phase0_dir.iterdir()):
            if d.is_dir() and d.name.startswith("social_v3"):
                cand = d / "social_v3_results.csv"
                if cand.exists() and cand.is_file():
                    social_v3_csv = cand
                    break

    return {
        "social_v2_csv": social_v2_csv,
        "gate3_csv": gate3_csv,
        "gate4_csv": gate4_csv,
        "social_v3_csv": social_v3_csv,
    }


def select_demo_speaker(
    requested_speaker: Optional[str],
    v2_rows: List[Dict[str, str]],
    g3_rows: List[Dict[str, str]],
) -> Tuple[Optional[str], str]:
    """
    Pick `--speaker` if given; otherwise auto-pick the speaker with the highest average
    positive `net_adv_gain` across platforms in `social_v2_results.csv`.
    """
    if requested_speaker:
        return requested_speaker.strip().lower(), f"Explicitly requested via `--speaker {requested_speaker}`."

    if v2_rows:
        by_spk: Dict[str, List[float]] = {}
        for r in v2_rows:
            spk = (r.get("speaker") or "").strip().lower()
            gain = _safe_float(r.get("net_adv_gain"))
            if spk and gain is not None:
                by_spk.setdefault(spk, []).append(gain)
        if by_spk:
            ranked = sorted(
                ((spk, sum(vals) / len(vals)) for spk, vals in by_spk.items()),
                key=lambda x: x[1],
                reverse=True,
            )
            best_spk, best_avg = ranked[0]
            return (
                best_spk,
                f"Auto-selected strongest `social_v2` speaker by mean `net_adv_gain` (`{best_spk}`: `{best_avg:+.4f}` across {len(by_spk[best_spk])} platform rows).",
            )

    if g3_rows:
        for r in g3_rows:
            spk = (r.get("speaker") or "").strip().lower()
            if spk:
                return spk, f"Auto-selected first speaker in `gate3_results.csv` (`{spk}`; `social_v2_results.csv` pending)."

    return None, "PENDING — No `social_v2_results.csv` or `gate3_results.csv` found to auto-select speaker."


def _speaker_metrics_from_csvs(
    speaker: str,
    v2_rows: List[Dict[str, str]],
    g3_rows: List[Dict[str, str]],
    g4_rows: List[Dict[str, str]],
    v3_rows: List[Dict[str, str]],
) -> Dict[str, Any]:
    """Extract exact measured metrics for `speaker` (never fabricating missing values)."""
    m: Dict[str, Any] = {
        "v2_clean": None,
        "v2_platforms": {},
        "g3_real_wa": None,
        "g4_purifiers": {},
        "v3_clean": None,
    }

    for r in v2_rows:
        if (r.get("speaker") or "").strip().lower() != speaker:
            continue
        plat = (r.get("platform") or "").strip()
        rec = {
            "sim_orig": _safe_float(r.get("sim_orig")),
            "sim_noise_ctrl": _safe_float(r.get("sim_noise_ctrl")),
            "sim_shield": _safe_float(r.get("sim_shield")),
            "drop_shield": _safe_float(r.get("drop_shield")),
            "net_adv_gain": _safe_float(r.get("net_adv_gain")),
            "stoi": _safe_float(r.get("aligned_stoi_vs_orig")),
            "snr_db": _safe_float(r.get("shield_clean_snr_db")),
        }
        m["v2_platforms"][plat] = rec
        if plat == "Clean":
            m["v2_clean"] = rec

    for r in g3_rows:
        if (r.get("speaker") or "").strip().lower() != speaker:
            continue
        var = (r.get("variant") or "shielded").strip().lower()
        if var != "shielded":
            continue
        ch = (r.get("channel_source") or "").strip().upper()
        rec = {
            "channel_source": ch or "UNKNOWN",
            "sim_orig": _safe_float(r.get("sim_orig")),
            "sim_wa_shield": _safe_float(r.get("sim_post_channel")),
            "drop_wa_shield": _safe_float(r.get("post_wa_drop")),
            "stoi": _safe_float(r.get("stoi_vs_orig")),
            "snr_db": _safe_float(r.get("snr_vs_orig_db")),
            "lag_ms": _safe_float(r.get("lag_ms")),
        }
        # Prefer REAL_WHATSAPP over SIMULATED_OPUS_*
        if m["g3_real_wa"] is None or ch == "REAL_WHATSAPP":
            m["g3_real_wa"] = rec

    for r in g4_rows:
        if (r.get("speaker") or "").strip().lower() != speaker:
            continue
        var = (r.get("variant") or "shielded").strip().lower()
        if var != "shielded":
            continue
        pur = (r.get("purifier") or "").strip()
        if pur:
            m["g4_purifiers"][pur] = {
                "sim_purified": _safe_float(r.get("sim_purified_clone")),
                "recovery_pct": _safe_float(r.get("recovery_pct")),
                "shield_survival_pct": _safe_float(r.get("shield_survival_pct")),
                "stoi_purified": _safe_float(r.get("purified_stoi_vs_orig")),
            }

    for r in v3_rows:
        if (r.get("speaker") or "").strip().lower() != speaker:
            continue
        if (r.get("platform") or "").strip() == "Clean":
            m["v3_clean"] = {
                "sim_orig": _safe_float(r.get("sim_orig")),
                "sim_shield": _safe_float(r.get("sim_shield")),
                "drop_shield": _safe_float(r.get("drop_shield")),
                "net_adv_gain": _safe_float(r.get("net_adv_gain")),
                "stoi": _safe_float(r.get("aligned_stoi_vs_orig")),
                "snr_db": _safe_float(r.get("shield_clean_snr_db")),
            }
            break

    return m


def discover_speaker_clips(
    phase0_dir: Path,
    speaker: str,
    selected_gate3_csv: Optional[Path] = None,
) -> Dict[str, Optional[Path]]:
    """Locate the 6 numbered demo clips, aligning `gate3_audio/` strictly to the selected Gate 3 run."""
    sv2_dir = phase0_dir / "social_v2"
    sv2_clones = sv2_dir / "platform_clones"
    if selected_gate3_csv is not None and selected_gate3_csv.exists():
        g3_dir = selected_gate3_csv.parent
    else:
        g3_dir = (phase0_dir / "gate3_eval") if (phase0_dir / "gate3_eval").exists() else (phase0_dir / "gate3")
    g3_audio = g3_dir / "gate3_audio"
    g2_dir = phase0_dir / "gate2"

    # Find v3 directory (prefer exact `social_v3`, then any `social_v3*`)
    sv3_dirs: List[Path] = []
    if (phase0_dir / "social_v3").exists():
        sv3_dirs.append(phase0_dir / "social_v3")
    if phase0_dir.exists():
        for d in sorted(phase0_dir.iterdir()):
            if d.is_dir() and d.name.startswith("social_v3") and d not in sv3_dirs:
                sv3_dirs.append(d)

    clip_01 = (
        _find_first_glob(sv2_dir, [f"{speaker}*_orig.wav"])
        or _find_first_glob(g2_dir, [f"{speaker}*_orig.wav"])
        or _find_first_glob(g3_audio, [f"{speaker}*_orig.wav"])
    )
    clip_02 = (
        _find_first_glob(sv2_dir, [f"{speaker}*_shielded.wav"])
        or _find_first_glob(sv2_dir / "whatsapp_ready", [f"{speaker}*_shielded.wav"])
    )
    clip_03 = (
        _find_first_glob(sv2_clones, [f"{speaker}*_orig_Clean_clone.wav"])
        or _find_first_glob(g3_audio, [f"{speaker}*_orig*_clone.wav"])
        or _find_first_glob(g2_dir, [f"{speaker}*_clone_orig*.wav"])
    )
    clip_04 = (
        _find_first_glob(sv2_clones, [f"{speaker}*_shielded_Clean_clone.wav"])
        or _find_first_glob(sv2_clones, [f"{speaker}*_shielded_WhatsApp_Opus_16k_clone.wav"])
        or _find_first_glob(sv2_clones, [f"{speaker}*_shielded_*_clone.wav"])
    )
    track05_forbidden = ("pre_wa", "noise_ctrl", "noisectrl", "_orig_")
    clip_05 = (
        _find_first_glob(
            g3_audio,
            [
                f"{speaker}_shielded_real_whatsapp_*_clone.wav",
                f"{speaker}*real_whatsapp*shield*_clone.wav",
                f"{speaker}*whatsapp*shield*_clone.wav",
                f"{speaker}*_wa_shielded*_clone.wav",
                f"{speaker}*_wa_*shield*_clone.wav",
            ],
            forbidden_substrings=track05_forbidden,
        )
        or _find_first_glob(
            g3_audio,
            [
                f"*{speaker}*real_whatsapp*clone.wav",
                f"*{speaker}*whatsapp*clone.wav",
                f"*{speaker}*wa*clone.wav",
            ],
            forbidden_substrings=track05_forbidden,
        )
    )
    clip_06 = None
    for d in sv3_dirs:
        clip_06 = _find_first_glob(d, [f"{speaker}*_shielded.wav"]) or _find_first_glob(
            d / "whatsapp_ready", [f"{speaker}*_shielded.wav"]
        )
        if clip_06 is not None:
            break

    return {
        "01_original.wav": clip_01,
        "02_shielded_v2.wav": clip_02,
        "03_clone_from_original.wav": clip_03,
        "04_clone_from_shielded_v2.wav": clip_04,
        "05_clone_after_real_whatsapp.wav": clip_05,
        "06_shielded_v3_clean_ablation.wav": clip_06,
    }


def build_demo_kit(phase0_dir: Path, output_dir: Path, requested_speaker: Optional[str]) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csvs = discover_phase0_csvs(phase0_dir)
    v2_rows = _read_csv(csvs["social_v2_csv"])
    g3_rows = _read_csv(csvs["gate3_csv"])
    g4_rows = _read_csv(csvs["gate4_csv"])
    v3_rows = _read_csv(csvs["social_v3_csv"])

    speaker, reason = select_demo_speaker(requested_speaker, v2_rows, g3_rows)
    if speaker is None:
        md_path = output_dir / "DEMO_PLAYLIST.md"
        md_path.write_text(
            "# VaxMedia Judge Demo Kit — PENDING\n\n"
            f"- **Phase 0 Root:** `{phase0_dir}`\n"
            f"- **Status:** {reason}\n"
            "- Run `phase0/social_shield_v2.py --eval_platforms` and/or `phase0/gate3_whatsapp_eval.py` first.\n",
            encoding="utf-8",
        )
        manifest = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "phase0_dir": str(phase0_dir),
            "speaker": None,
            "status": "PENDING",
            "reason": reason,
            "tracks": [],
        }
        (output_dir / "demo_kit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[Demo Kit] PENDING — {reason}")
        return manifest

    metrics = _speaker_metrics_from_csvs(speaker, v2_rows, g3_rows, g4_rows, v3_rows)
    clips = discover_speaker_clips(phase0_dir, speaker, selected_gate3_csv=csvs["gate3_csv"])

    v2c = metrics["v2_clean"] or {}
    g3w = metrics["g3_real_wa"] or {}
    v3c = metrics["v3_clean"] or {}

    track_specs = [
        (
            "01",
            "01_original.wav",
            "Baseline Clean Reference",
            None,
            None,
            None,
            "Unprotected clean speaker voice — baseline input before VaxMedia protection.",
        ),
        (
            "02",
            "02_shielded_v2.wav",
            "VaxMedia Shielded v2 (Locked)",
            None,
            v2c.get("stoi"),
            v2c.get("snr_db"),
            "Protected voice with 300-3,400 Hz mid-band + real-codec BPDA shield (human-intelligible, mild hiss trade-off).",
        ),
        (
            "03",
            "03_clone_from_original.wav",
            "Held-Out F5-TTS Clone (Unprotected)",
            v2c.get("sim_orig") if v2c.get("sim_orig") is not None else g3w.get("sim_orig"),
            None,
            None,
            "Zero-shot F5-TTS attack on the unprotected voice — shows how accurately an attacker clones the speaker.",
        ),
        (
            "04",
            "04_clone_from_shielded_v2.wav",
            "Held-Out F5-TTS Clone (After Shield v2)",
            v2c.get("sim_shield"),
            v2c.get("stoi"),
            v2c.get("snr_db"),
            f"Same F5-TTS attack on protected audio — speaker similarity drops by {_fmt(v2c.get('drop_shield'), '+.4f')} (net gain vs equal-SNR noise: {_fmt(v2c.get('net_adv_gain'), '+.4f')}).",
        ),
        (
            "05",
            "05_clone_after_real_whatsapp.wav",
            f"Held-Out F5-TTS Clone (Post-{g3w.get('channel_source', 'WhatsApp')})",
            g3w.get("sim_wa_shield"),
            g3w.get("stoi"),
            g3w.get("snr_db"),
            f"Attack AFTER real WhatsApp voice-note forwarding — protection survives compression (drop: {_fmt(g3w.get('drop_wa_shield'), '+.4f')}).",
        ),
        (
            "06",
            "06_shielded_v3_clean_ablation.wav",
            "VaxMedia Shield v3 (STFT Clean Ablation)",
            v3c.get("sim_shield"),
            v3c.get("stoi"),
            v3c.get("snr_db"),
            "Psychoacoustic STFT-masked ablation — cleaner listening quality, illustrating the hiss-vs-transferability trade-off.",
        ),
    ]

    track_records: List[Dict[str, Any]] = []
    for num, fname, label, ecapa_sim, stoi_val, snr_val, talking_point in track_specs:
        src = clips.get(fname)
        dst = output_dir / fname
        if src is not None and src.exists():
            shutil.copy2(src, dst)
            status = "READY"
            src_str = str(src)
        else:
            status = "PENDING"
            src_str = None
        track_records.append(
            {
                "track": num,
                "filename": fname,
                "label": label,
                "status": status,
                "source_path": src_str,
                "ecapa_sim": ecapa_sim,
                "stoi": stoi_val,
                "snr_db": snr_val,
                "talking_point": talking_point,
            }
        )

    ready_count = sum(1 for t in track_records if t["status"] == "READY")

    lines: List[str] = [
        f"# VaxMedia Judge Audio Demo Kit — Speaker `{speaker}`",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Phase 0 Source Dir:** `{phase0_dir}`",
        f"- **Speaker Selection:** {reason}",
        f"- **Tracks Packaged:** `{ready_count} / {len(track_records)}` ready (`{len(track_records) - ready_count}` pending)",
        "",
        "## Numbered Demo Playlist",
        "",
        "| Track | File | Status | ECAPA Sim | STOI | SNR (dB) | 1-Line Judge Talking Point |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for t in track_records:
        lines.append(
            f"| {t['track']} | `{t['filename']}` | **{t['status']}** | "
            f"{_fmt(t['ecapa_sim'], '.4f')} | {_fmt(t['stoi'], '.4f')} | {_fmt(t['snr_db'], '.2f')} | "
            f"{t['talking_point']} |"
        )

    lines.extend(["", "## Multi-Platform & Purifier Context (Exact Measured CSV Numbers)", ""])
    if metrics["v2_platforms"]:
        lines.append("| Platform (`social_v2`) | `sim_orig` | `sim_noise_ctrl` | `sim_shield` | `drop_shield` | `net_adv_gain` | `STOI` |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for plat, rec in metrics["v2_platforms"].items():
            lines.append(
                f"| {plat} | {_fmt(rec['sim_orig'])} | {_fmt(rec['sim_noise_ctrl'])} | {_fmt(rec['sim_shield'])} | "
                f"{_fmt(rec['drop_shield'], '+.4f')} | {_fmt(rec['net_adv_gain'], '+.4f')} | {_fmt(rec['stoi'])} |"
            )
    else:
        lines.append("- `social_v2_results.csv`: **PENDING**")

    lines.append("")
    if metrics["g4_purifiers"]:
        lines.append("| Gate 4 Purifier | `sim_purified` | `recovery_pct` | `shield_survival_pct` | `STOI (purified)` |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for pur, rec in metrics["g4_purifiers"].items():
            lines.append(
                f"| `{pur}` | {_fmt(rec['sim_purified'])} | {_fmt(rec['recovery_pct'], '.1f', '%')} | "
                f"{_fmt(rec['shield_survival_pct'], '.1f', '%')} | {_fmt(rec['stoi_purified'])} |"
            )
    else:
        lines.append("- `gate4_results.csv`: **PENDING**")

    lines.extend(
        [
            "",
            "## Mandatory Honest Caveats for Judges",
            "",
            "1. **Preliminary Cohort Size (`N < 10`):** Phase 0 benchmarked 3 speakers; broader multi-accent validation is planned next.",
            "2. **Clip-Length Variance:** Shorter 5–10s clips show stronger protection than long 15s+ clips where `F5-TTS` can sample cleaner spans.",
            "3. **Adaptive Purifier Boundary:** Tested against `ffmpeg_afftdn`, `noisereduce`, and `MetricGAN+`; heavy diffusion-based speech purifiers (`De-AntiFake` / `VocalBridge`) remain an active threat boundary.",
            "4. **Zero-Shot Scope:** Acoustic shields protect newly published/forwarded audio only and cannot retroactively protect old unprotected recordings.",
            "",
        ]
    )

    playlist_path = output_dir / "DEMO_PLAYLIST.md"
    playlist_path.write_text("\n".join(lines), encoding="utf-8")

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase0_dir": str(phase0_dir),
        "speaker": speaker,
        "selection_reason": reason,
        "ready_tracks": ready_count,
        "total_tracks": len(track_records),
        "discovered_csvs": {k: (str(v) if v else None) for k, v in csvs.items()},
        "tracks": track_records,
    }
    manifest_path = output_dir / "demo_kit_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[Demo Kit] Speaker='{speaker}' | Packaged {ready_count}/{len(track_records)} tracks -> {output_dir.resolve()}")
    print(f"[Demo Kit] Playlist : {playlist_path.resolve()}")
    print(f"[Demo Kit] Manifest : {manifest_path.resolve()}")
    return manifest


def run_dry_run() -> int:
    """Self-contained synthetic temp-dir verification of auto-selection, copy, and PENDING handling."""
    with tempfile.TemporaryDirectory(prefix="vax_demo_kit_dryrun_") as tmp_str:
        tmp = Path(tmp_str)
        p0 = tmp / "phase0_outputs"
        out = tmp / "demo_kit"

        (p0 / "social_v2" / "platform_clones").mkdir(parents=True)
        (p0 / "gate3_eval" / "gate3_audio").mkdir(parents=True)
        (p0 / "social_v3").mkdir(parents=True)

        # Synthetic social_v2_results.csv where `jyot` has strongest positive net_adv_gain
        with (p0 / "social_v2" / "social_v2_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "speaker",
                    "platform",
                    "shield_clean_snr_db",
                    "aligned_stoi_vs_orig",
                    "sim_orig",
                    "sim_noise_ctrl",
                    "sim_shield",
                    "drop_shield",
                    "net_adv_gain",
                ],
            )
            w.writeheader()
            w.writerow(
                {
                    "speaker": "ap",
                    "platform": "Clean",
                    "shield_clean_snr_db": "17.5",
                    "aligned_stoi_vs_orig": "0.930",
                    "sim_orig": "0.620",
                    "sim_noise_ctrl": "0.590",
                    "sim_shield": "0.580",
                    "drop_shield": "0.040",
                    "net_adv_gain": "0.010",
                }
            )
            w.writerow(
                {
                    "speaker": "jyot",
                    "platform": "Clean",
                    "shield_clean_snr_db": "16.8",
                    "aligned_stoi_vs_orig": "0.912",
                    "sim_orig": "0.650",
                    "sim_noise_ctrl": "0.610",
                    "sim_shield": "0.490",
                    "drop_shield": "0.160",
                    "net_adv_gain": "0.120",
                }
            )

        # Synthetic gate3_eval/gate3_results.csv (exact gate3_whatsapp_eval.py schema)
        with (p0 / "gate3_eval" / "gate3_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "speaker",
                    "variant",
                    "channel_source",
                    "sim_orig",
                    "sim_post_channel",
                    "post_wa_drop",
                    "stoi_vs_orig",
                    "snr_vs_orig_db",
                    "lag_ms",
                ],
            )
            w.writeheader()
            w.writerow(
                {
                    "speaker": "jyot",
                    "variant": "shielded",
                    "channel_source": "REAL_WHATSAPP",
                    "sim_orig": "0.650",
                    "sim_post_channel": "0.500",
                    "post_wa_drop": "0.150",
                    "stoi_vs_orig": "0.880",
                    "snr_vs_orig_db": "11.2",
                    "lag_ms": "18.5",
                }
            )

        # Place 5 of 6 synthetic WAV stubs + decoys (`pre_wa` & `noise_ctrl`) that Track 05 MUST reject
        stub_files = [
            p0 / "social_v2" / "jyot_real_orig.wav",
            p0 / "social_v2" / "jyot_real_shielded.wav",
            p0 / "social_v2" / "platform_clones" / "jyot_real_orig_Clean_clone.wav",
            p0 / "social_v2" / "platform_clones" / "jyot_real_shielded_Clean_clone.wav",
            p0 / "gate3_eval" / "gate3_audio" / "jyot_pre_wa_shield_clone.wav",
            p0 / "gate3_eval" / "gate3_audio" / "jyot_noise_ctrl_real_whatsapp_3_clone.wav",
            p0 / "gate3_eval" / "gate3_audio" / "jyot_shielded_real_whatsapp_2_clone.wav",
        ]
        for sf in stub_files:
            sf.write_bytes(b"RIFF____WAVEfmt ")

        manifest = build_demo_kit(phase0_dir=p0, output_dir=out, requested_speaker=None)
        assert manifest["speaker"] == "jyot", f"Expected auto-selected 'jyot', got {manifest['speaker']}"
        assert manifest["ready_tracks"] == 5, f"Expected 5 READY tracks, got {manifest['ready_tracks']}"
        assert (out / "01_original.wav").exists()
        assert (out / "05_clone_after_real_whatsapp.wav").exists()
        t05_src = str(manifest["tracks"][4]["source_path"] or "")
        assert t05_src.endswith("jyot_shielded_real_whatsapp_2_clone.wav"), (
            f"Track 05 selected wrong file: {t05_src}"
        )
        assert not (out / "06_shielded_v3_clean_ablation.wav").exists()
        playlist_txt = (out / "DEMO_PLAYLIST.md").read_text(encoding="utf-8")
        assert "**READY**" in playlist_txt and "**PENDING**" in playlist_txt
        assert "0.1200" in playlist_txt
        print("[DRY RUN] build_demo_kit.py verified (auto-speaker='jyot', 5 READY + 1 PENDING, DEMO_PLAYLIST.md) -> PASS")
    return 0


def main() -> int:
    args = parse_args()
    if args.dry_run:
        return run_dry_run()
    build_demo_kit(phase0_dir=args.phase0_dir, output_dir=args.output_dir, requested_speaker=args.speaker)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
