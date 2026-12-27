#!/usr/bin/env python3
"""
Phase 0 — Blind Human Listening Check Packager & Tally (`phase0/build_blind_test_pack.py`).

Pure Python stdlib utility that prepares an unbiased A/B/C human listening test from
`demo_kit_manifest.json` (`01_original.wav` as `reference_original.wav`, and available
clones `03_clone_from_original.wav`, `04_clone_from_shielded_v2.wav`,
`05_clone_after_real_whatsapp.wav` shuffled deterministically into `sample_A.wav`,
`sample_B.wav`, `sample_C.wav`).

Strict Anti-Bias & Hygiene Invariants (`AGENTS.md`):
  - Pure Python stdlib only (zero new pip packages).
  - ZERO label leakage in sample filenames or `FRIEND_INSTRUCTIONS.txt` (raters never see
    words like "shielded", "unprotected", "clone", or "WhatsApp").
  - Private mapping is stored solely in `answer_key.json` and decoded automatically when
    `--responses_csv` (`rater_id,sample_A,sample_B,sample_C` with `Yes`/`Doubt`/`No`) is tallied.
"""

from __future__ import annotations

import os

# Mandatory headless Matplotlib guard BEFORE any other imports
os.environ["MPLBACKEND"] = "Agg"

import argparse
import csv
import json
import random
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CANDIDATE_TRACK_ORDER: Tuple[Tuple[str, str], ...] = (
    ("03_clone_from_original.wav", "Unprotected Baseline Clone (Track 03)"),
    ("04_clone_from_shielded_v2.wav", "Pre-Upload Shielded v2 Clone (Track 04)"),
    ("05_clone_after_real_whatsapp.wav", "Post-Real-WhatsApp Shielded Clone (Track 05)"),
)
SAMPLE_LETTERS: Tuple[str, ...] = ("A", "B", "C")
VALID_RESPONSES = {"yes": "Yes", "doubt": "Doubt", "no": "No"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a randomized blind human listening pack from demo_kit and optionally tally rater CSV responses."
    )
    parser.add_argument(
        "--demo_kit_dir",
        type=Path,
        default=Path("outputs") / "demo_kit",
        help="Directory created by build_demo_kit.py containing demo_kit_manifest.json and 01..05 WAVs.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Output folder for blind test pack and tally (default: <demo_kit_dir>/blind_test).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic shuffle seed for sample_A/B/C assignment (default: 42).",
    )
    parser.add_argument(
        "--responses_csv",
        type=Path,
        default=None,
        help="Optional CSV of friend responses (columns: rater_id,sample_A,sample_B,sample_C with Yes/Doubt/No).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Verify deterministic shuffle, zero label leakage in FRIEND_INSTRUCTIONS.txt, and responses_csv tally math.",
    )
    return parser.parse_args()


def _build_friend_instructions(sample_names: List[str]) -> str:
    sample_list_str = ", ".join(f"{s}.wav" for s in sample_names)
    csv_hdr = "rater_id," + ",".join(sample_names)
    csv_ex = "friend_01," + ",".join(["Yes" if i == 0 else "No" for i in range(len(sample_names))])
    lines = [
        "======================================================================",
        "BLIND VOICE LISTENING CHECK — INSTRUCTIONS FOR LISTENERS",
        "======================================================================",
        "",
        "Thank you for helping with a quick 1-minute listening test!",
        "Please use earphones/headphones in a quiet room.",
        "",
        "STEP 1:",
        "  Pehle `reference_original.wav` dhyan se suno (2 baar sun sakte ho).",
        "  (First, listen carefully to `reference_original.wav` to learn this person's voice.)",
        "",
        "STEP 2:",
        f"  Ab baari-baari se yeh audio files suno: {sample_list_str}",
        "  (Now listen one by one to each sample clip.)",
        "",
        "QUESTION FOR EACH SAMPLE:",
        '  "Kya yeh `reference_original` wale insaan ki awaaz lag rahi hai?"',
        '  ("Does this sample sound like the SAME person as `reference_original`?")',
        "",
        "  Choose ONLY one option per sample:",
        "    - Yes   : Haan, wahi insaan bol raha hai (Clearly the same person)",
        "    - Doubt : Thoda doubt / ajeeb lag raha hai, pakka nahi (Uncertain / noticeably altered)",
        "    - No    : Nahi, yeh alag insaan ki awaaz hai (Different person)",
        "",
        "STEP 3 (Reply Format):",
        "  Send your answers in this exact CSV row format:",
        f"    {csv_hdr}",
        f"    {csv_ex}",
        "",
    ]
    return "\n".join(lines)


def build_blind_pack(demo_kit_dir: Path, output_dir: Path, seed: int) -> Dict[str, Any]:
    if not demo_kit_dir.exists() or not demo_kit_dir.is_dir():
        raise FileNotFoundError(
            f"--demo_kit_dir not found: {demo_kit_dir.resolve()} (run phase0/build_demo_kit.py first)."
        )
    manifest_path = demo_kit_dir / "demo_kit_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"demo_kit_manifest.json not found in {demo_kit_dir.resolve()} (run phase0/build_demo_kit.py first)."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ref_src = demo_kit_dir / "01_original.wav"
    if not ref_src.is_file():
        raise FileNotFoundError(f"Reference original clip missing: {ref_src.resolve()}")

    track_meta_by_file: Dict[str, Dict[str, Any]] = {
        str(t.get("filename")): t for t in (manifest.get("tracks") or []) if t.get("filename")
    }

    available_candidates: List[Dict[str, Any]] = []
    for fname, cond_label in CANDIDATE_TRACK_ORDER:
        c_path = demo_kit_dir / fname
        if c_path.is_file():
            t_info = track_meta_by_file.get(fname, {})
            available_candidates.append(
                {
                    "filename": fname,
                    "condition_label": cond_label,
                    "track": t_info.get("track"),
                    "ecapa_sim": t_info.get("ecapa_sim"),
                    "stoi": t_info.get("stoi"),
                    "snr_db": t_info.get("snr_db"),
                    "src_path": c_path,
                }
            )

    if not available_candidates:
        raise RuntimeError(
            f"No candidate clips (03/04/05) found in {demo_kit_dir.resolve()} to construct a blind listening test."
        )

    rng = random.Random(seed)
    shuffled = list(available_candidates)
    rng.shuffle(shuffled)

    output_dir.mkdir(parents=True, exist_ok=True)
    ref_dst = output_dir / "reference_original.wav"
    shutil.copy2(ref_src, ref_dst)

    mapping: Dict[str, Dict[str, Any]] = {}
    sample_names: List[str] = []
    for idx, item in enumerate(shuffled):
        sample_key = f"sample_{SAMPLE_LETTERS[idx]}"
        sample_names.append(sample_key)
        dst_wav = output_dir / f"{sample_key}.wav"
        shutil.copy2(item["src_path"], dst_wav)
        mapping[sample_key] = {
            "sample_file": dst_wav.name,
            "original_filename": item["filename"],
            "original_track": item["track"],
            "condition_label": item["condition_label"],
            "ecapa_sim": item["ecapa_sim"],
            "stoi": item["stoi"],
            "snr_db": item["snr_db"],
        }

    instructions_txt = _build_friend_instructions(sample_names)
    instr_path = output_dir / "FRIEND_INSTRUCTIONS.txt"
    instr_path.write_text(instructions_txt, encoding="utf-8", newline="\n")

    answer_key = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "warning": "PRIVATE EXPERIMENTER KEY — DO NOT SHARE THIS FILE WITH LISTENERS BEFORE COLLECTING RESPONSES.",
        "seed": seed,
        "speaker": manifest.get("speaker"),
        "demo_kit_dir": str(demo_kit_dir),
        "reference_file": "reference_original.wav",
        "samples": mapping,
    }
    key_path = output_dir / "answer_key.json"
    key_path.write_text(json.dumps(answer_key, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(
        f"[Blind Pack] Packaged reference_original.wav + {len(sample_names)} anonymized samples "
        f"({', '.join(sample_names)}) -> {output_dir.resolve()}"
    )
    print(f"[Blind Pack] Share ONLY reference_original.wav, sample_*.wav, and FRIEND_INSTRUCTIONS.txt (keep answer_key.json private!).")
    return answer_key


def tally_responses(output_dir: Path, responses_csv: Path) -> Dict[str, Any]:
    key_path = output_dir / "answer_key.json"
    if not key_path.is_file():
        raise FileNotFoundError(
            f"answer_key.json not found in {output_dir.resolve()}. Build the blind test pack first before tallying."
        )
    if not responses_csv.is_file():
        raise FileNotFoundError(f"--responses_csv file not found: {responses_csv.resolve()}")

    answer_key = json.loads(key_path.read_text(encoding="utf-8"))
    samples_map: Dict[str, Dict[str, Any]] = answer_key.get("samples") or {}
    expected_cols = list(samples_map.keys())

    with responses_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"--responses_csv contains zero rater rows: {responses_csv}")

    counts: Dict[str, Dict[str, int]] = {
        s_key: {"Yes": 0, "Doubt": 0, "No": 0, "total": 0} for s_key in expected_cols
    }

    for r_idx, row in enumerate(rows, start=1):
        rater = str(row.get("rater_id") or f"rater_{r_idx}").strip()
        for s_key in expected_cols:
            raw_ans = str(row.get(s_key) or "").strip().lower()
            if not raw_ans:
                raise ValueError(f"Missing response for '{s_key}' on rater '{rater}' (row {r_idx}).")
            if raw_ans not in VALID_RESPONSES:
                raise ValueError(
                    f"Invalid response '{row.get(s_key)}' for '{s_key}' on rater '{rater}' "
                    "(expected Yes, Doubt, or No)."
                )
            norm_ans = VALID_RESPONSES[raw_ans]
            counts[s_key][norm_ans] += 1
            counts[s_key]["total"] += 1

    # Order tally rows cleanly by original track filename (03 -> 04 -> 05)
    decoded_rows: List[Dict[str, Any]] = []
    for s_key, meta in sorted(samples_map.items(), key=lambda kv: str(kv[1].get("original_filename", ""))):
        c = counts[s_key]
        tot = max(c["total"], 1)
        yes_pct = round(100.0 * c["Yes"] / tot, 1)
        doubt_pct = round(100.0 * c["Doubt"] / tot, 1)
        no_pct = round(100.0 * c["No"] / tot, 1)
        not_fooled_pct = round(100.0 * (c["No"] + c["Doubt"]) / tot, 1)
        decoded_rows.append(
            {
                "blind_sample": s_key,
                "original_filename": meta["original_filename"],
                "condition_label": meta["condition_label"],
                "ecapa_sim": meta.get("ecapa_sim"),
                "n_raters": c["total"],
                "yes_count": c["Yes"],
                "doubt_count": c["Doubt"],
                "no_count": c["No"],
                "yes_same_speaker_pct": yes_pct,
                "doubt_pct": doubt_pct,
                "no_diff_speaker_pct": no_pct,
                "not_convinced_no_plus_doubt_pct": not_fooled_pct,
            }
        )

    now_utc = datetime.now(timezone.utc).isoformat()
    md_lines = [
        f"# VaxMedia Blind Human Listening Check Tally — Speaker `{answer_key.get('speaker')}`",
        "",
        f"- **Tallied (UTC):** {now_utc}",
        f"- **Raters (`N`):** `{len(rows)}` (`{responses_csv.name}`)",
        f"- **Shuffle Seed:** `{answer_key.get('seed')}`",
        "",
        "| Decoded Track | Blind Code | Held-Out ECAPA Sim | Raters (`N`) | `Yes` (Same Voice %) | `Doubt` (%) | `No` (Diff Voice %) | `No + Doubt` (Clone Rejected / Doubted %) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for d in decoded_rows:
        ecapa_s = f"{float(d['ecapa_sim']):.4f}" if d.get("ecapa_sim") is not None else "N/A"
        md_lines.append(
            f"| **{d['condition_label']}** (`{d['original_filename']}`) | `{d['blind_sample']}` | `{ecapa_s}` | "
            f"{d['n_raters']} | `{d['yes_same_speaker_pct']:.1f}%` ({d['yes_count']}) | "
            f"`{d['doubt_pct']:.1f}%` ({d['doubt_count']}) | `{d['no_diff_speaker_pct']:.1f}%` ({d['no_count']}) | "
            f"**`{d['not_convinced_no_plus_doubt_pct']:.1f}%`** |"
        )
    md_lines.append("")

    tally_md = output_dir / "blind_test_tally.md"
    tally_json = output_dir / "blind_test_tally.json"
    payload = {
        "tallied_at_utc": now_utc,
        "speaker": answer_key.get("speaker"),
        "seed": answer_key.get("seed"),
        "num_raters": len(rows),
        "results": decoded_rows,
    }
    tally_md.write_text("\n".join(md_lines), encoding="utf-8", newline="\n")
    tally_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[Blind Tally] Decoded {len(rows)} rater(s) -> {tally_md.resolve()}")
    return payload


def run_dry_run() -> int:
    """Verify deterministic shuffle, zero label leaks in FRIEND_INSTRUCTIONS.txt, and tally % decoding."""
    tiny_wav = (
        b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
        b"\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
    )
    with tempfile.TemporaryDirectory(prefix="vax_blind_pack_dryrun_") as tmp_str:
        tmp = Path(tmp_str)
        dk = tmp / "demo_kit"
        out1 = tmp / "blind_1"
        out2 = tmp / "blind_2"
        dk.mkdir(parents=True)

        for fn in (
            "01_original.wav",
            "03_clone_from_original.wav",
            "04_clone_from_shielded_v2.wav",
            "05_clone_after_real_whatsapp.wav",
        ):
            (dk / fn).write_bytes(tiny_wav)

        manifest = {
            "speaker": "jyot",
            "tracks": [
                {"track": "01", "filename": "01_original.wav", "status": "READY", "ecapa_sim": None},
                {"track": "03", "filename": "03_clone_from_original.wav", "status": "READY", "ecapa_sim": 0.7222},
                {"track": "04", "filename": "04_clone_from_shielded_v2.wav", "status": "READY", "ecapa_sim": 0.5300},
                {"track": "05", "filename": "05_clone_after_real_whatsapp.wav", "status": "READY", "ecapa_sim": 0.4561},
            ],
        }
        (dk / "demo_kit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        k1 = build_blind_pack(demo_kit_dir=dk, output_dir=out1, seed=42)
        k2 = build_blind_pack(demo_kit_dir=dk, output_dir=out2, seed=42)
        assert k1["samples"] == k2["samples"], "Deterministic seed=42 shuffle mismatch!"

        # Check zero label leaks in FRIEND_INSTRUCTIONS.txt
        instr = (out1 / "FRIEND_INSTRUCTIONS.txt").read_text(encoding="utf-8").lower()
        for forbidden in ("shield", "whatsapp", "unprotected", "clone", "03_", "04_", "05_"):
            assert forbidden not in instr, f"Label leak '{forbidden}' detected in FRIEND_INSTRUCTIONS.txt!"

        # Reverse-map to craft deterministic 4-rater synthetic responses
        sample_for_orig = next(s for s, m in k1["samples"].items() if m["original_filename"].startswith("03_"))
        sample_for_v2 = next(s for s, m in k1["samples"].items() if m["original_filename"].startswith("04_"))
        sample_for_wa = next(s for s, m in k1["samples"].items() if m["original_filename"].startswith("05_"))

        resp_csv = tmp / "responses.csv"
        with resp_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["rater_id", "sample_A", "sample_B", "sample_C"])
            w.writeheader()
            # 4 raters: Track 03 gets 4/4 Yes (100%); Track 04 gets 1 Yes, 1 Doubt, 2 No (75% No+Doubt); Track 05 gets 4/4 No (100% No)
            for i in range(4):
                row = {"rater_id": f"r{i+1}"}
                row[sample_for_orig] = "Yes"
                row[sample_for_v2] = "Yes" if i == 0 else ("Doubt" if i == 1 else "No")
                row[sample_for_wa] = "No"
                w.writerow(row)

        tally = tally_responses(output_dir=out1, responses_csv=resp_csv)
        by_fn = {r["original_filename"]: r for r in tally["results"]}
        assert abs(by_fn["03_clone_from_original.wav"]["yes_same_speaker_pct"] - 100.0) < 1e-6
        assert abs(by_fn["04_clone_from_shielded_v2.wav"]["not_convinced_no_plus_doubt_pct"] - 75.0) < 1e-6
        assert abs(by_fn["05_clone_after_real_whatsapp.wav"]["no_diff_speaker_pct"] - 100.0) < 1e-6
        print("[DRY RUN] build_blind_test_pack.py verified (deterministic shuffle + zero leaks + tally math) -> PASS")
    return 0


def main() -> int:
    args = parse_args()
    if args.dry_run:
        return run_dry_run()

    out_dir = args.output_dir if args.output_dir is not None else (args.demo_kit_dir / "blind_test")
    if args.responses_csv is not None:
        if not (out_dir / "answer_key.json").is_file() and (args.demo_kit_dir / "demo_kit_manifest.json").is_file():
            build_blind_pack(demo_kit_dir=args.demo_kit_dir, output_dir=out_dir, seed=args.seed)
        tally_responses(output_dir=out_dir, responses_csv=args.responses_csv)
    else:
        build_blind_pack(demo_kit_dir=args.demo_kit_dir, output_dir=out_dir, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
