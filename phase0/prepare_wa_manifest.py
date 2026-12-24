#!/usr/bin/env python3
"""
Phase 0 Utility: Zero-Typo Gate 3 WhatsApp Audio Manifest Builder & Validator.

Helps map raw phone-exported WhatsApp files (e.g. `WhatsApp Audio 2026-12-23 at 14.05.11.ogg`)
into the exact JSON/CSV manifest schema expected by `phase0/gate3_whatsapp_eval.py --manifest`
without manually renaming files.

Modes:
  1. Template Generation (default):
     Probes every audio file in `--wa_dir` via `eval_utils.probe_audio_metadata`, prints codec,
     duration, bitrate, and modification timestamp, and writes `<wa_dir>/manifest_template.json`
     with `"TODO_FILL_SPEAKER"` and `"TODO_FILL_VARIANT"` placeholders.
  2. Strict Validation (`--validate` or `--validate <path>`):
     Verifies the edited JSON/CSV manifest has zero remaining `"TODO_..."` placeholders,
     matches on-disk files in `--wa_dir`, uses valid variants (`shielded`, `noise_ctrl`, `orig`),
     and uses canonical Gate 3 speaker IDs (e.g. `ap`, `jyot`, `raj` rather than `ap_real`).
"""

from __future__ import annotations

import os

# Mandatory headless Matplotlib guard BEFORE any scientific/audio imports
os.environ["MPLBACKEND"] = "Agg"

import argparse
import csv
import datetime
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_utils as eu  # noqa: E402

ALLOWED_VARIANTS = ("shielded", "noise_ctrl", "orig")
WA_MEDIA_EXTENSIONS = eu.AUDIO_EXTENSIONS | {".mp4", ".mov"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build or validate a WhatsApp filename manifest for phase0/gate3_whatsapp_eval.py."
    )
    parser.add_argument(
        "--wa_dir",
        type=Path,
        required=True,
        help="Directory containing WhatsApp-forwarded audio/video files (.ogg/.opus/.m4a/.wav/.mp4/.mov).",
    )
    parser.add_argument(
        "--speakers",
        type=str,
        default="",
        help="Comma-separated speaker stems or IDs (e.g. 'ap_real,jyot_real,raj_real' or 'ap,jyot,raj').",
    )
    parser.add_argument(
        "--output_manifest",
        type=Path,
        default=None,
        help="Output manifest template path (default: <wa_dir>/manifest_template.json).",
    )
    parser.add_argument(
        "--validate",
        nargs="?",
        const="__USE_OUTPUT_MANIFEST__",
        default=None,
        help="Validate an edited manifest JSON/CSV (defaults to --output_manifest if no path argument given).",
    )
    return parser.parse_args()


def parse_canonical_speakers(raw_speakers: str) -> Tuple[List[str], List[str]]:
    """
    Normalize speaker tokens to match gate3_whatsapp_eval.py's `stem.split('_')[0].lower()`
    convention (e.g. 'ap_real,jyot_real,raj_real' -> ['ap', 'jyot', 'raj']).
    """
    if not raw_speakers.strip():
        return [], []
    raw_tokens = [tok.strip() for tok in raw_speakers.split(",") if tok.strip()]
    canonical: List[str] = []
    stripped_notes: List[str] = []
    for tok in raw_tokens:
        norm = Path(tok).stem.lower().split("_")[0]
        if norm != tok.lower():
            stripped_notes.append(f"'{tok}' -> '{norm}'")
        if norm and norm not in canonical:
            canonical.append(norm)
    return canonical, stripped_notes


def normalize_variant_strict(raw: str) -> Optional[str]:
    v = raw.strip().lower()
    if v in ("shielded", "shield", "adv", "vax"):
        return "shielded"
    if v in ("noise_ctrl", "noise", "noisectrl", "control", "ctrl"):
        return "noise_ctrl"
    if v in ("orig", "original", "clean", "real"):
        return "orig"
    return None


def scan_wa_directory(wa_dir: Path) -> List[Tuple[Path, Dict[str, Any], str]]:
    """Probe and list all audio files in wa_dir sorted by modification timestamp then name."""
    if not wa_dir.exists():
        raise FileNotFoundError(f"--wa_dir does not exist: {wa_dir.resolve()}")

    discovered: List[Tuple[float, Path]] = []
    for p in wa_dir.iterdir():
        if p.is_file() and p.suffix.lower() in WA_MEDIA_EXTENSIONS:
            discovered.append((p.stat().st_mtime, p))

    if not discovered:
        raise RuntimeError(f"No media files ({sorted(WA_MEDIA_EXTENSIONS)}) found in {wa_dir.resolve()}")

    discovered.sort(key=lambda pair: (pair[0], pair[1].name.lower()))
    records: List[Tuple[Path, Dict[str, Any], str]] = []
    for mtime, p in discovered:
        meta = eu.probe_audio_metadata(p)
        mtime_iso = datetime.datetime.fromtimestamp(mtime, tz=datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        records.append((p, meta, mtime_iso))
    return records


def print_probed_files(records: List[Tuple[Path, Dict[str, Any], str]]) -> None:
    rows: List[List[str]] = []
    for idx, (p, meta, mtime_iso) in enumerate(records, start=1):
        rows.append(
            [
                str(idx),
                p.name,
                str(meta.get("codec") or "unknown"),
                eu.format_metric(meta.get("duration_sec"), ".2f"),
                eu.format_metric(meta.get("bitrate_kbps"), ".1f"),
                str(meta.get("sample_rate") or "N/A"),
                mtime_iso,
            ]
        )
    eu.print_ascii_table(
        title="=== Probed WhatsApp Directory Audio Files (Sorted by Timestamp) ===",
        headers=["#", "filename", "codec", "dur_s", "kbps", "sr_hz", "mtime_utc"],
        rows=rows,
        left_align_cols=3,
    )


def generate_template(
    records: List[Tuple[Path, Dict[str, Any], str]],
    canonical_speakers: List[str],
    out_path: Path,
) -> None:
    """
    Emit draft JSON manifest strictly matching gate3_whatsapp_eval.py's dict schema:
      { "<filename>": { "speaker": "...", "variant": "...", ... } }
    Note: No top-level metadata keys are inserted because gate3_whatsapp_eval.py iterates
    over all top-level keys as filenames.
    """
    template: Dict[str, Dict[str, Any]] = {}
    for p, meta, mtime_iso in records:
        entry: Dict[str, Any] = {
            "speaker": "TODO_FILL_SPEAKER",
            "variant": "TODO_FILL_VARIANT",
            "duration_sec": meta.get("duration_sec"),
            "codec": meta.get("codec"),
            "bitrate_kbps": meta.get("bitrate_kbps"),
            "mtime_utc": mtime_iso,
        }
        if canonical_speakers:
            entry["allowed_speakers"] = canonical_speakers
        entry["allowed_variants"] = list(ALLOWED_VARIANTS)
        template[p.name] = entry

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(template, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[Template Created] {out_path.resolve()}")
    if canonical_speakers:
        print(f"  Allowed speaker IDs : {', '.join(canonical_speakers)}")
    print(f"  Allowed variants    : {', '.join(ALLOWED_VARIANTS)}")
    print(
        f"  Next step -> Edit '{out_path.name}' to replace TODO_FILL_SPEAKER / TODO_FILL_VARIANT, then run:\n"
        f"    python phase0/prepare_wa_manifest.py --wa_dir \"{out_path.parent}\" "
        f"--output_manifest \"{out_path}\" --validate"
    )


def validate_manifest(
    manifest_path: Path,
    wa_dir: Path,
    canonical_speakers: List[str],
    on_disk_names: List[str],
) -> int:
    """Strictly validate an edited JSON or CSV manifest against Gate 3 schema & on-disk files."""
    if not manifest_path.exists():
        print(f"[VALIDATION FAILED] Manifest file does not exist: {manifest_path.resolve()}")
        return 1

    errors: List[str] = []
    entries: List[Tuple[str, str, str]] = []  # (filename, speaker, variant_raw)
    suffix = manifest_path.suffix.lower()

    try:
        if suffix == ".json":
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for fname, meta in raw.items():
                    if not isinstance(meta, dict) or "speaker" not in meta or "variant" not in meta:
                        errors.append(
                            f"Entry '{fname}': must be an object containing 'speaker' and 'variant' "
                            "(do not place top-level comment keys in JSON dict manifests)."
                        )
                        continue
                    entries.append((Path(fname).name, str(meta["speaker"]).strip(), str(meta["variant"]).strip()))
            elif isinstance(raw, list):
                for idx, item in enumerate(raw):
                    if not isinstance(item, dict) or not {"filename", "speaker", "variant"} <= set(item.keys()):
                        errors.append(
                            f"List item #{idx}: must contain 'filename', 'speaker', and 'variant'."
                        )
                        continue
                    entries.append(
                        (
                            Path(str(item["filename"])).name,
                            str(item["speaker"]).strip(),
                            str(item["variant"]).strip(),
                        )
                    )
            else:
                errors.append("JSON root must be an object or an array of objects.")
        elif suffix == ".csv":
            with manifest_path.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for idx, row in enumerate(reader, start=1):
                    fname = str(row.get("filename") or row.get("file") or "").strip()
                    spk = str(row.get("speaker") or "").strip()
                    var = str(row.get("variant") or "").strip()
                    if not fname or not spk or not var:
                        errors.append(f"CSV row #{idx}: missing filename, speaker, or variant ({row}).")
                        continue
                    entries.append((Path(fname).name, spk, var))
        else:
            errors.append(f"Unsupported manifest extension '{suffix}' (expected .json or .csv).")
    except Exception as exc:
        print(f"[VALIDATION FAILED] Could not parse '{manifest_path}': {exc}")
        return 1

    if not entries and not errors:
        errors.append("Manifest contains zero file mappings.")

    seen_files: set[str] = set()
    seen_pairs: Dict[Tuple[str, str], str] = {}
    on_disk_set = set(on_disk_names)

    for fname, spk_raw, var_raw in entries:
        if fname in seen_files:
            errors.append(f"Duplicate filename entry in manifest: '{fname}'.")
        seen_files.add(fname)

        if "TODO" in spk_raw.upper():
            errors.append(f"File '{fname}': speaker still has unedited placeholder '{spk_raw}'.")
        if "TODO" in var_raw.upper():
            errors.append(f"File '{fname}': variant still has unedited placeholder '{var_raw}'.")

        fpath = wa_dir / fname
        if not fpath.exists():
            errors.append(f"File '{fname}': not found inside --wa_dir ({wa_dir.resolve()}).")

        spk_low = spk_raw.lower()
        if "_" in spk_low and "TODO" not in spk_raw.upper():
            suggested = spk_low.split("_")[0]
            errors.append(
                f"File '{fname}': speaker '{spk_raw}' contains an underscore suffix. "
                f"gate3_whatsapp_eval.py indexes speakers by prefix — use '{suggested}' instead."
            )
        elif canonical_speakers and "TODO" not in spk_raw.upper() and spk_low not in canonical_speakers:
            errors.append(
                f"File '{fname}': speaker '{spk_raw}' is not in --speakers list {canonical_speakers}."
            )

        norm_var = normalize_variant_strict(var_raw)
        if norm_var is None and "TODO" not in var_raw.upper():
            errors.append(
                f"File '{fname}': invalid variant '{var_raw}' (expected one of {list(ALLOWED_VARIANTS)})."
            )

        if "TODO" not in spk_raw.upper() and norm_var is not None:
            pair = (spk_low, norm_var)
            if pair in seen_pairs:
                errors.append(
                    f"Duplicate (speaker='{spk_low}', variant='{norm_var}') mapped by both "
                    f"'{seen_pairs[pair]}' and '{fname}'."
                )
            else:
                seen_pairs[pair] = fname

    unmapped = sorted(on_disk_set - seen_files)
    if unmapped:
        print(f"[Note] {len(unmapped)} audio file(s) in --wa_dir are not listed in manifest: {unmapped}")

    if errors:
        print(f"\n[VALIDATION FAILED] Found {len(errors)} issue(s) in {manifest_path.resolve()}:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print(f"\n[VALIDATED OK] {len(entries)} file mapping(s) verified in {manifest_path.resolve()}")
    print(f"  Ready for Gate 3 -> --wa_dir \"{wa_dir}\" --manifest \"{manifest_path}\"")
    return 0


def main() -> int:
    args = parse_args()
    canonical_speakers, stripped_notes = parse_canonical_speakers(args.speakers)
    if stripped_notes:
        print(
            f"[Info] Normalized --speakers to Gate 3 prefix IDs: {', '.join(stripped_notes)} "
            f"-> {canonical_speakers}"
        )

    records = scan_wa_directory(args.wa_dir)
    print_probed_files(records)
    on_disk_names = [p.name for p, _, _ in records]

    default_manifest = args.output_manifest or (args.wa_dir / "manifest_template.json")

    if args.validate is not None:
        target_manifest = (
            default_manifest if args.validate == "__USE_OUTPUT_MANIFEST__" else Path(args.validate)
        )
        return validate_manifest(
            manifest_path=target_manifest,
            wa_dir=args.wa_dir,
            canonical_speakers=canonical_speakers,
            on_disk_names=on_disk_names,
        )

    generate_template(records=records, canonical_speakers=canonical_speakers, out_path=default_manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
