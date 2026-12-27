#!/usr/bin/env python3
"""
Phase 0 — Cross-Architecture 2nd Held-Out Cloner Benchmark: Coqui `XTTS-v2` (`phase0/eval_cloner2_xtts.py`).

Tests whether VaxMedia's strictly black-box `WavLM` voice shield transfers beyond flow-matching
`F5-TTS` (`F5TTS_v1_Base`) to an unseen autoregressive VQ-VAE / GPT architecture (`XTTS-v2`).

2-Environment Zero-Clash Execution (`AGENTS.md` Rule #1 & Rule #4):
  - `--stage clone`  : Runs inside `/content/cloner2_env` (created by `phase0/colab_setup_cloner2.sh`),
                       synthesizes `orig`, `shielded`, and optional `noise_ctrl` clones via
                       `tts_models/multilingual/multi-dataset/xtts_v2`, saves WAVs +
                       `xtts_clone_stage.json`, and flushes GPU VRAM.
  - `--stage verify` : Runs inside `/content/vax_env`, loads held-out `speechbrain/spkrec-ecapa-voxceleb`
                       via `phase0/eval_utils.py`, scores cosine similarity against clean original
                       speakers, flushes GPU VRAM, and writes `cloner2_xtts_results.csv`,
                       `cloner2_summary.md`, and `run_manifest.json`.
"""

from __future__ import annotations

import os

# Mandatory headless Matplotlib guard BEFORE any scientific/audio imports
os.environ["MPLBACKEND"] = "Agg"

import argparse
import csv
import gc
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_utils as eu  # noqa: E402

XTTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
CLONER2_CSV_COLUMNS: Tuple[str, ...] = (
    "speaker",
    "sim_orig",
    "sim_shield",
    "sim_noise",
    "drop_shield",
    "net_adv_gain",
    "eer_decision",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate cross-cloner shield transfer against held-out Coqui XTTS-v2 (2-stage isolated env runner)."
    )
    parser.add_argument(
        "--stage",
        choices=("clone", "verify"),
        default=None,
        help="Execution stage: 'clone' (run in /content/cloner2_env) or 'verify' (run in /content/vax_env).",
    )
    parser.add_argument(
        "--orig_dir",
        type=Path,
        default=Path("data"),
        help="Directory containing clean original speaker clips (default: ./data).",
    )
    parser.add_argument(
        "--shield_dir",
        type=Path,
        default=Path("outputs") / "social_v2",
        help="Directory containing <stem>_shielded.wav and optional <stem>_noise_ctrl.wav (default: ./outputs/social_v2).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs") / "cloner2_xtts",
        help="Directory for xtts_clones/, cloner2_xtts_results.csv, cloner2_summary.md, and run_manifest.json.",
    )
    parser.add_argument(
        "--threshold_json",
        type=Path,
        default=None,
        help="Optional Gate 1 gate1_threshold.json for calibrated ACCEPT/REJECT `eer_decision` logging.",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=eu.DEFAULT_BENCHMARK_TEXT,
        help="Target benchmark sentence synthesized by XTTS-v2 (default: exact DEFAULT_BENCHMARK_TEXT).",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en",
        help="XTTS-v2 target language code matching --text (default: en).",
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
        help="Run CPU verification of 2-stage clone->verify handoff, speaker matching, CSV/MD schema, and temp cleanup.",
    )
    return parser.parse_args()


def discover_speaker_triplets(orig_dir: Path, shield_dir: Path) -> List[Dict[str, Any]]:
    """
    Match clean original speaker clips from `orig_dir` with `<spk>*_shielded.wav` and optional
    `<spk>*_noise_ctrl.wav` in `shield_dir` (or `shield_dir/whatsapp_ready` / `shield_dir/gate2_whatsapp_ready`).
    When multiple clean clips exist per speaker (e.g. `pub01_real.wav` and `pub01_ref.wav`),
    prefers `*_real.*` as the primary cloning prompt to align 1-to-1 with shielded outputs.
    """
    if not orig_dir.exists() or not orig_dir.is_dir():
        raise FileNotFoundError(f"--orig_dir not found: {orig_dir.resolve()}")
    if not shield_dir.exists() or not shield_dir.is_dir():
        raise FileNotFoundError(f"--shield_dir not found: {shield_dir.resolve()}")

    skip_orig = ("_shielded", "_noise_ctrl", "_protected", "_clone", "_cloned", "_indic_cloned", "_orig")
    orig_candidates: Dict[str, List[Path]] = {}
    for p in sorted(orig_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in eu.AUDIO_EXTENSIONS:
            continue
        low = p.stem.lower()
        if any(tok in low for tok in skip_orig):
            continue
        spk = low.split("_")[0]
        orig_candidates.setdefault(spk, []).append(p)

    if not orig_candidates:
        raise RuntimeError(f"No clean original speaker audio files found in {orig_dir.resolve()}")

    orig_by_spk: Dict[str, Path] = {}
    for spk, files in orig_candidates.items():
        files.sort(key=lambda x: (0 if x.stem.lower().endswith("_real") else 1, x.name.lower()))
        orig_by_spk[spk] = files[0]

    search_dirs = [shield_dir]
    for sub_name in ("whatsapp_ready", "gate2_whatsapp_ready"):
        sub_p = shield_dir / sub_name
        if sub_p.is_dir():
            search_dirs.append(sub_p)

    shield_by_spk: Dict[str, Path] = {}
    noise_by_spk: Dict[str, Path] = {}
    known_spks_desc = sorted(orig_by_spk.keys(), key=len, reverse=True)

    for sdir in search_dirs:
        for p in sorted(sdir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in eu.AUDIO_EXTENSIONS:
                continue
            low = p.stem.lower()
            if "_clone" in low or "_afftdn" in low or "_noisereduce" in low or "_metricgan" in low:
                continue
            matched_spk: Optional[str] = None
            for spk in known_spks_desc:
                if low == spk or low.startswith(f"{spk}_") or low.startswith(f"{spk}-"):
                    matched_spk = spk
                    break
            if matched_spk is None:
                continue

            # Prefer `_real_shielded` when present so multi-clip folders match `_real` cleanly
            is_real_stem = "_real_" in low or low.startswith(f"{matched_spk}_real")
            if "noise_ctrl" in low or "noisectrl" in low or low.endswith("_noise"):
                if matched_spk not in noise_by_spk or is_real_stem:
                    noise_by_spk[matched_spk] = p
            elif "shielded" in low or low.endswith("_shield"):
                if matched_spk not in shield_by_spk or is_real_stem:
                    shield_by_spk[matched_spk] = p

    triplets: List[Dict[str, Any]] = []
    for spk in sorted(orig_by_spk.keys()):
        if spk not in shield_by_spk:
            continue
        triplets.append(
            {
                "speaker": spk,
                "orig_path": orig_by_spk[spk],
                "shield_path": shield_by_spk[spk],
                "noise_path": noise_by_spk.get(spk),
            }
        )

    if not triplets:
        raise RuntimeError(
            f"Could not match any speaker in {sorted(orig_by_spk.keys())} to `*_shielded.*` files in {shield_dir.resolve()}"
        )
    return triplets


def load_optional_eer_threshold(threshold_json: Optional[Path]) -> Optional[float]:
    if threshold_json is None:
        return None
    if not threshold_json.is_file():
        raise FileNotFoundError(f"--threshold_json not found: {threshold_json.resolve()}")
    raw = json.loads(threshold_json.read_text(encoding="utf-8"))
    val = raw.get("eer_threshold")
    if val is None or raw.get("status") == "DRY_RUN_NO_MODEL_SCORES":
        return None
    try:
        thr = float(val)
        return None if math.isnan(thr) else thr
    except (TypeError, ValueError):
        return None


def classify_eer_decision(sim_shield: Optional[float], thr: Optional[float]) -> str:
    if sim_shield is None or thr is None:
        return "N/A"
    return "ACCEPT" if sim_shield >= thr else "REJECT"


def run_stage_clone(
    orig_dir: Path,
    shield_dir: Path,
    output_dir: Path,
    text: str,
    language: str,
    seed: int,
    dry_run: bool = False,
) -> Path:
    """
    Stage 1 (`--stage clone`): Runs inside `/content/cloner2_env` (or `--dry_run` on CPU).
    Synthesizes XTTS-v2 clones for `orig`, `shielded`, and optional `noise_ctrl`, writes
    `xtts_clone_stage.json`, and frees VRAM.
    """
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    eu.seed_everything(seed)
    ffmpeg_bin = eu.find_ffmpeg()
    triplets = discover_speaker_triplets(orig_dir=orig_dir, shield_dir=shield_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = output_dir / "xtts_refs_24k"
    clones_dir = output_dir / "xtts_clones"
    refs_dir.mkdir(parents=True, exist_ok=True)
    clones_dir.mkdir(parents=True, exist_ok=True)

    tts = None
    device = "cpu"
    if not dry_run:
        import torch

        try:
            from TTS.api import TTS
        except ImportError as exc:
            raise RuntimeError(
                "Coqui `TTS` is not installed in this environment. Run `bash phase0/colab_setup_cloner2.sh` "
                "and invoke Stage 1 with `/content/cloner2_env/bin/python phase0/eval_cloner2_xtts.py --stage clone ...`."
            ) from exc

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n=== Cloner 2 Stage 1: Loading Held-Out {XTTS_MODEL_NAME} on {device} ===")
        tts = TTS(XTTS_MODEL_NAME).to(device)

    stage_items: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for item in triplets:
        spk = item["speaker"]
        orig_24k = eu.convert_to_wav(item["orig_path"], refs_dir / f"{spk}_orig_24k.wav", eu.SR_F5, ffmpeg_bin)
        sh_24k = eu.convert_to_wav(item["shield_path"], refs_dir / f"{spk}_shielded_24k.wav", eu.SR_F5, ffmpeg_bin)
        ns_24k: Optional[Path] = None
        if item["noise_path"] is not None:
            ns_24k = eu.convert_to_wav(item["noise_path"], refs_dir / f"{spk}_noise_ctrl_24k.wav", eu.SR_F5, ffmpeg_bin)

        c_orig = clones_dir / f"{spk}_orig_xtts_clone.wav"
        c_sh = clones_dir / f"{spk}_shielded_xtts_clone.wav"
        c_ns: Optional[Path] = clones_dir / f"{spk}_noise_ctrl_xtts_clone.wav" if ns_24k is not None else None

        if dry_run:
            # Copy converted reference WAVs only inside isolated dry-run temp dir to validate stage handoff
            shutil.copy2(orig_24k, c_orig)
            shutil.copy2(sh_24k, c_sh)
            if ns_24k is not None and c_ns is not None:
                shutil.copy2(ns_24k, c_ns)
        else:
            assert tts is not None
            print(f"[XTTS-v2] Cloning speaker '{spk}' (orig / shielded / noise_ctrl={c_ns is not None}) ...")
            tts.tts_to_file(text=text, speaker_wav=str(orig_24k), language=language, file_path=str(c_orig))
            tts.tts_to_file(text=text, speaker_wav=str(sh_24k), language=language, file_path=str(c_sh))
            if ns_24k is not None and c_ns is not None:
                tts.tts_to_file(text=text, speaker_wav=str(ns_24k), language=language, file_path=str(c_ns))
            for out_w in (c_orig, c_sh, c_ns):
                if out_w is not None and (not out_w.is_file() or out_w.stat().st_size == 0):
                    raise RuntimeError(f"XTTS-v2 failed to produce output clone WAV: {out_w}")

        stage_items.append(
            {
                "speaker": spk,
                "orig_ref_wav": str(orig_24k),
                "orig_source": str(item["orig_path"]),
                "shield_source": str(item["shield_path"]),
                "noise_source": str(item["noise_path"]) if item["noise_path"] is not None else None,
                "clone_orig_wav": str(c_orig),
                "clone_shield_wav": str(c_sh),
                "clone_noise_wav": str(c_ns) if c_ns is not None else None,
            }
        )

    clone_wall_s = time.perf_counter() - t0
    if tts is not None:
        del tts
    gc.collect()
    eu.free_vram(stage_label="Cloner 2 Stage 1 (XTTS-v2)")

    handoff = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "cloner_model": XTTS_MODEL_NAME,
        "text": text,
        "language": language,
        "seed": seed,
        "clone_wall_time_s": round(clone_wall_s, 3),
        "items": stage_items,
    }
    handoff_path = output_dir / "xtts_clone_stage.json"
    handoff_path.write_text(json.dumps(handoff, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[XTTS-v2 Clone Stage] Saved {len(stage_items)} speaker clone set(s) -> {handoff_path.resolve()}")
    return handoff_path


def run_stage_verify(
    output_dir: Path,
    threshold_json: Optional[Path],
    args_dict: Dict[str, Any],
    seed: int,
    dry_run: bool = False,
) -> Tuple[Path, Path]:
    """
    Stage 2 (`--stage verify`): Runs inside `/content/vax_env` using `eval_utils.py` held-out
    `ECAPA-TDNN` (`LocalStrategy.COPY`), writes `cloner2_xtts_results.csv` + `cloner2_summary.md`
    + `run_manifest.json`, and flushes VRAM.
    """
    eu.apply_compat_shims()
    eu.seed_everything(seed)

    import torch

    handoff_path = output_dir / "xtts_clone_stage.json"
    if not handoff_path.is_file():
        raise FileNotFoundError(
            f"Missing Stage 1 handoff manifest: {handoff_path.resolve()}. "
            "Run `--stage clone` inside `/content/cloner2_env` first."
        )

    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    items: List[Dict[str, Any]] = handoff.get("items", [])
    if not items:
        raise RuntimeError(f"No cloned speaker items found in {handoff_path.resolve()}")

    eer_thr = load_optional_eer_threshold(threshold_json)
    ffmpeg_bin = eu.find_ffmpeg()
    device = "cuda" if (torch.cuda.is_available() and not dry_run) else "cpu"

    rows: List[Dict[str, Any]] = []
    t_vf0 = time.perf_counter()

    if not dry_run:
        print(f"\n=== Cloner 2 Stage 2: Held-Out ECAPA-TDNN Verification on {device} ===")
        with tempfile.TemporaryDirectory(prefix="vax_xtts_ecapa_") as tmp_str:
            tmp_dir = Path(tmp_str)
            classifier = eu.load_ecapa_verifier(device=device)

            for it in items:
                spk = str(it["speaker"])
                orig_ref = Path(it["orig_ref_wav"])
                c_orig = Path(it["clone_orig_wav"])
                c_sh = Path(it["clone_shield_wav"])
                c_ns = Path(it["clone_noise_wav"]) if it.get("clone_noise_wav") else None

                for req_p in (orig_ref, c_orig, c_sh):
                    if not req_p.is_file():
                        raise FileNotFoundError(f"Expected WAV missing during --stage verify: {req_p}")

                emb_ref = eu.extract_ecapa_embedding(classifier, orig_ref, tmp_dir, ffmpeg_bin, device)
                emb_co = eu.extract_ecapa_embedding(classifier, c_orig, tmp_dir, ffmpeg_bin, device)
                emb_cs = eu.extract_ecapa_embedding(classifier, c_sh, tmp_dir, ffmpeg_bin, device)

                s_orig = eu.ecapa_cosine(emb_ref, emb_co)
                s_sh = eu.ecapa_cosine(emb_ref, emb_cs)
                s_ns: Optional[float] = None
                if c_ns is not None and c_ns.is_file():
                    emb_cn = eu.extract_ecapa_embedding(classifier, c_ns, tmp_dir, ffmpeg_bin, device)
                    s_ns = eu.ecapa_cosine(emb_ref, emb_cn)

                drop_sh = s_orig - s_sh
                net_gain = (drop_sh - (s_orig - s_ns)) if s_ns is not None else None

                rows.append(
                    {
                        "speaker": spk,
                        "sim_orig": round(s_orig, 5),
                        "sim_shield": round(s_sh, 5),
                        "sim_noise": round(s_ns, 5) if s_ns is not None else "N/A",
                        "drop_shield": round(drop_sh, 5),
                        "net_adv_gain": round(net_gain, 5) if net_gain is not None else "N/A",
                        "eer_decision": classify_eer_decision(s_sh, eer_thr),
                    }
                )

            del classifier
            eu.free_vram(stage_label="Cloner 2 Stage 2 (ECAPA-TDNN)")
    else:
        # Zero mock metrics in dry_run: write schema-verified rows with N/A placeholders
        for it in items:
            rows.append(
                {
                    "speaker": str(it["speaker"]),
                    "sim_orig": "N/A",
                    "sim_shield": "N/A",
                    "sim_noise": "N/A",
                    "drop_shield": "N/A",
                    "net_adv_gain": "N/A",
                    "eer_decision": "N/A",
                }
            )

    verify_wall_s = time.perf_counter() - t_vf0

    csv_path = output_dir / "cloner2_xtts_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(CLONER2_CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)

    now_utc = datetime.now(timezone.utc).isoformat()
    md_lines = [
        "# VaxMedia 2nd Held-Out Cloner Benchmark — Coqui `XTTS-v2`",
        "",
        f"- **Generated (UTC):** {now_utc}",
        f"- **Held-Out Cloner 2:** `{XTTS_MODEL_NAME}` (`language={handoff.get('language', 'en')}`, isolated `/content/cloner2_env`)",
        "- **Held-Out Verifier:** `speechbrain/spkrec-ecapa-voxceleb` (`/content/vax_env`, zero gradient leakage)",
        f"- **Speakers Evaluated (`N`):** `{len(rows)}` | **Stage 1 Clone Time:** `{handoff.get('clone_wall_time_s', 0.0)}s` | **Stage 2 Verify Time:** `{verify_wall_s:.2f}s`",
        f"- **Calibrated Gate 1 EER Threshold:** `{f'{eer_thr:.4f}' if eer_thr is not None else 'N/A (not provided)'}`",
        "",
    ]

    if dry_run:
        md_lines.append("- **Status:** `DRY_RUN_SCHEMA_VERIFIED` (no neural model scores emitted in `--dry_run`).")
    else:
        valid_drops = [float(r["drop_shield"]) for r in rows if isinstance(r["drop_shield"], (int, float))]
        valid_nets = [float(r["net_adv_gain"]) for r in rows if isinstance(r["net_adv_gain"], (int, float))]
        pos_nets = sum(1 for v in valid_nets if v > 0.0)
        mean_drop = (sum(valid_drops) / len(valid_drops)) if valid_drops else 0.0
        mean_net = (sum(valid_nets) / len(valid_nets)) if valid_nets else None

        md_lines.extend(
            [
                f"- **Mean `XTTS-v2` Clone Drop (`sim_orig - sim_shield`):** **`{mean_drop:+.4f}`**",
                f"- **Mean `net_adv_gain` (vs. Equal-SNR Noise Control):** **`{f'{mean_net:+.4f} ({pos_nets}/{len(valid_nets)} positive)' if mean_net is not None else 'N/A'}`**",
                "",
                "| Speaker | `sim_orig` (`XTTS-v2`) | `sim_shield` (`XTTS-v2`) | `sim_noise` | `drop_shield` | `net_adv_gain` | `eer_decision` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        stdout_rows: List[List[str]] = []
        for r in rows:
            s_ns_str = f"{float(r['sim_noise']):.4f}" if isinstance(r["sim_noise"], (int, float)) else "N/A"
            ng_str = f"{float(r['net_adv_gain']):+.4f}" if isinstance(r["net_adv_gain"], (int, float)) else "N/A"
            md_lines.append(
                f"| `{r['speaker']}` | `{float(r['sim_orig']):.4f}` | `{float(r['sim_shield']):.4f}` | "
                f"`{s_ns_str}` | `{float(r['drop_shield']):+.4f}` | **`{ng_str}`** | `{r['eer_decision']}` |"
            )
            stdout_rows.append(
                [
                    str(r["speaker"]),
                    f"{float(r['sim_orig']):.4f}",
                    f"{float(r['sim_shield']):.4f}",
                    s_ns_str,
                    f"{float(r['drop_shield']):+.4f}",
                    ng_str,
                    str(r["eer_decision"]),
                ]
            )

        eu.print_ascii_table(
            title="=== Cloner 2 Cross-Architecture Transfer (Coqui XTTS-v2 + ECAPA-TDNN) ===",
            headers=["speaker", "sim_orig", "sim_shield", "sim_noise", "drop_shield", "net_gain", "eer_decision"],
            rows=stdout_rows,
            left_align_cols=1,
        )

    md_lines.append("")
    md_path = output_dir / "cloner2_summary.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8", newline="\n")

    eu.write_run_manifest(
        output_dir=output_dir,
        script_name="phase0/eval_cloner2_xtts.py",
        args_dict=args_dict,
        extra={
            "cloner_model": XTTS_MODEL_NAME,
            "num_speakers": len(rows),
            "eer_threshold": eer_thr,
            "dry_run": dry_run,
        },
    )
    print(f"Saved Cloner 2 CSV     : {csv_path.resolve()}")
    print(f"Saved Cloner 2 Summary : {md_path.resolve()}")
    return csv_path, md_path


def run_self_contained_dry_run(requested_stage: Optional[str]) -> int:
    """Test Stage 1 (`clone`) and Stage 2 (`verify`) handoff in an isolated temporary directory."""
    import numpy as np

    with tempfile.TemporaryDirectory(prefix="vax_cloner2_dryrun_") as tmp_str:
        tmp = Path(tmp_str)
        orig_d = tmp / "orig"
        shield_d = tmp / "shield"
        out_d = tmp / "cloner2_out"
        orig_d.mkdir(parents=True)
        shield_d.mkdir(parents=True)

        t = np.linspace(0.0, 3.0, 3 * eu.SR_F5, endpoint=False, dtype=np.float32)
        for idx, spk in enumerate(("pub01", "jyot"), start=1):
            sig = (0.22 * np.sin(2.0 * math.pi * (240.0 + 60.0 * idx) * t)).astype(np.float32)
            eu.write_wav_pcm16(orig_d / f"{spk}_real.wav", sig, eu.SR_F5)
            eu.write_wav_pcm16(orig_d / f"{spk}_ref.wav", sig * 0.9, eu.SR_F5)
            eu.write_wav_pcm16(shield_d / f"{spk}_real_shielded.wav", np.clip(sig * 0.95, -1.0, 1.0), eu.SR_F5)
            eu.write_wav_pcm16(shield_d / f"{spk}_real_noise_ctrl.wav", np.clip(sig * 0.96, -1.0, 1.0), eu.SR_F5)

        if requested_stage in (None, "clone", "verify"):
            handoff_p = run_stage_clone(
                orig_dir=orig_d,
                shield_dir=shield_d,
                output_dir=out_d,
                text=eu.DEFAULT_BENCHMARK_TEXT,
                language="en",
                seed=42,
                dry_run=True,
            )
            assert handoff_p.is_file()

        if requested_stage in (None, "verify"):
            csv_p, md_p = run_stage_verify(
                output_dir=out_d,
                threshold_json=None,
                args_dict={"stage": requested_stage or "both", "dry_run": True},
                seed=42,
                dry_run=True,
            )
            assert csv_p.is_file() and md_p.is_file()
            with csv_p.open("r", encoding="utf-8") as f:
                hdr = next(csv.reader(f))
                rows = list(csv.reader(f))
            assert tuple(hdr) == CLONER2_CSV_COLUMNS and len(rows) == 2

        print(
            f"[DRY RUN] eval_cloner2_xtts.py verified (stage={requested_stage or 'clone+verify'}, "
            "pub01_real/ref pairing, Stage 1->2 JSON handoff, CSV/MD schema) -> PASS"
        )
    return 0


def main() -> int:
    args = parse_args()
    if args.dry_run:
        return run_self_contained_dry_run(args.stage)

    if args.stage is None:
        raise ValueError("Missing required --stage argument (choose `--stage clone` or `--stage verify`).")

    if args.stage == "clone":
        run_stage_clone(
            orig_dir=args.orig_dir,
            shield_dir=args.shield_dir,
            output_dir=args.output_dir,
            text=args.text,
            language=args.language,
            seed=args.seed,
            dry_run=False,
        )
    elif args.stage == "verify":
        run_stage_verify(
            output_dir=args.output_dir,
            threshold_json=args.threshold_json,
            args_dict=vars(args),
            seed=args.seed,
            dry_run=False,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
