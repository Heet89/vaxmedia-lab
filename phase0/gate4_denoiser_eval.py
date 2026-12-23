#!/usr/bin/env python3
"""
Phase 0 — Gate 4: 3-Tier Adaptive Purifier / Denoiser Attack Survival Benchmark.

Tests whether an adaptive attacker can strip VaxMedia's voice shield before zero-shot
F5-TTS voice cloning using three progressively stronger purification tiers:
  Tier 1 : ffmpeg_afftdn   (Telecom adaptive FFT Wiener/spectral denoiser: afftdn=nf=-25)
  Tier 2 : noisereduce     (Classical spectral gating; non-stationary by default or --nr_stationary)
  Tier 3 : metricgan_plus  (Neural speech enhancement: speechbrain/metricgan-plus-voicebank @ 16 kHz)
  Opt    : demucs_cli      (Only if explicitly requested via --purifiers AND already installed)

Strict Sequential Tesla T4 (15 GB VRAM) Lifecycle:
  Stage A : Purify reference clips (loads MetricGAN+ alone -> saves WAVs -> free_vram()).
  Stage B : Held-out F5-TTS cloner alone -> clones all purified & missing baseline clips -> free_vram().
  Stage C : Held-out ECAPA-TDNN verifier alone -> scores clones against clean original voice -> free_vram().
"""

from __future__ import annotations

import os

# Mandatory headless Matplotlib guard BEFORE any scientific/audio imports
os.environ["MPLBACKEND"] = "Agg"

import argparse
import csv
import inspect
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_utils as eu  # noqa: E402

METRICGAN_REPO = "speechbrain/metricgan-plus-voicebank"
METRICGAN_CACHE_DIR = Path("pretrained_models") / "metricgan-plus-voicebank"
SUPPORTED_PURIFIERS = ("ffmpeg_afftdn", "noisereduce", "metricgan_plus", "demucs_cli")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 0 Gate 4: 3-Tier Adaptive Purifier Survival Benchmark (Purifiers -> F5-TTS + ECAPA-TDNN)."
    )
    parser.add_argument(
        "--orig_dir",
        type=Path,
        default=Path("data"),
        help="Directory containing clean original speaker clips (e.g. ap_real.ogg, jyot_real.ogg).",
    )
    parser.add_argument(
        "--shielded_dir",
        type=Path,
        default=Path("outputs") / "gate2" / "gate2_whatsapp_ready",
        help="Directory containing shielded (and optional noise_ctrl) clips from Gate 2 or Gate 3.",
    )
    parser.add_argument(
        "--input_variant",
        choices=("shielded", "noise_ctrl"),
        default="shielded",
        help="Primary input variant to purify (default: shielded).",
    )
    parser.add_argument(
        "--include_noise_ctrl",
        action="store_true",
        help="Also purify <stem>_noise_ctrl.* clips to compare denoiser behavior on random noise vs PGD shield.",
    )
    parser.add_argument(
        "--gate_baseline_csv",
        type=Path,
        default=None,
        help="Optional Gate 2 or Gate 3 results CSV to reuse sim_orig and unpurified sim_shield/sim_noise.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs") / "gate4",
        help="Output directory for gate4_audio/, gate4_results.csv, and run_manifest.json.",
    )
    parser.add_argument(
        "--nfe_step",
        type=int,
        default=32,
        help="Held-out F5-TTS flow-matching NFE steps (default: 32).",
    )
    parser.add_argument(
        "--nr_stationary",
        action="store_true",
        help="Use stationary=True in noisereduce (default: stationary=False non-stationary gating).",
    )
    parser.add_argument(
        "--purifiers",
        type=str,
        default="ffmpeg_afftdn,noisereduce,metricgan_plus",
        help="Comma-separated purifier list (default: ffmpeg_afftdn,noisereduce,metricgan_plus; optional: demucs_cli).",
    )
    parser.add_argument(
        "--gen_text",
        type=str,
        default=eu.DEFAULT_BENCHMARK_TEXT,
        help="Target text synthesized by held-out F5-TTS cloner.",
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
        help="Verify purifier registry, real ffmpeg_afftdn filter, xcorr alignment, and safe_pct_metric edge cases.",
    )
    return parser.parse_args()


def parse_purifier_list(raw: str) -> List[str]:
    names = [p.strip().lower() for p in raw.split(",") if p.strip()]
    if not names:
        raise ValueError("--purifiers cannot be empty.")
    for name in names:
        if name not in SUPPORTED_PURIFIERS:
            raise ValueError(
                f"Unknown purifier '{name}'. Supported purifiers: {', '.join(SUPPORTED_PURIFIERS)}"
            )
    return list(dict.fromkeys(names))


def discover_originals(orig_dir: Path) -> Dict[str, Path]:
    if not orig_dir.exists():
        raise FileNotFoundError(f"--orig_dir does not exist: {orig_dir.resolve()}")

    skip_tokens = ("_shielded", "_noise_ctrl", "_clone_", "_indic_cloned", "_cloned_")
    speakers: Dict[str, Path] = {}
    for p in sorted(orig_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in eu.AUDIO_EXTENSIONS:
            continue
        if any(t in p.stem.lower() for t in skip_tokens):
            continue
        spk = p.stem.split("_")[0].lower()
        speakers.setdefault(spk, p)
    if not speakers:
        raise RuntimeError(f"No clean original speaker clips found in {orig_dir.resolve()}")
    return speakers


def discover_variant_inputs(
    shielded_dir: Path,
    known_speakers: Dict[str, Path],
    variants_wanted: List[str],
) -> List[Dict[str, Any]]:
    """Find matching <speaker>_*_<variant>.* clips in shielded_dir."""
    if not shielded_dir.exists():
        raise FileNotFoundError(f"--shielded_dir does not exist: {shielded_dir.resolve()}")

    found: Dict[Tuple[str, str], Path] = {}
    for p in sorted(shielded_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in eu.AUDIO_EXTENSIONS:
            continue
        low = p.stem.lower()
        if "_clone" in low:
            continue

        matched_spk: Optional[str] = None
        for spk in sorted(known_speakers.keys(), key=len, reverse=True):
            if low == spk or low.startswith(f"{spk}_") or low.startswith(f"{spk}-"):
                matched_spk = spk
                break
        if matched_spk is None:
            continue

        if "noise_ctrl" in low or "noisectrl" in low or low.endswith("_noise"):
            var = "noise_ctrl"
        elif "shielded" in low or low.endswith("_shield"):
            var = "shielded"
        else:
            continue

        if var in variants_wanted:
            found.setdefault((matched_spk, var), p)

    items: List[Dict[str, Any]] = []
    for spk in sorted(known_speakers):
        for var in variants_wanted:
            if (spk, var) in found:
                items.append({"speaker": spk, "variant": var, "path": found[(spk, var)]})

    if not items:
        raise RuntimeError(
            f"No matching {variants_wanted} audio files for speakers {sorted(known_speakers)} "
            f"found in {shielded_dir.resolve()}"
        )
    return items


def load_optional_baselines(csv_path: Optional[Path]) -> Dict[str, Dict[str, float]]:
    """Load pre-computed sim_orig / sim_shield / sim_noise from Gate 2 or Gate 3 CSV if provided."""
    baselines: Dict[str, Dict[str, float]] = {}
    if csv_path is None:
        return baselines
    if not csv_path.exists():
        raise FileNotFoundError(f"--gate_baseline_csv does not exist: {csv_path.resolve()}")

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            spk = str(row.get("speaker", "")).strip().lower()
            if not spk:
                continue
            b = baselines.setdefault(spk, {})
            if row.get("sim_orig"):
                try:
                    b["sim_orig"] = float(row["sim_orig"])
                except ValueError:
                    pass
            # Gate 2 style columns
            if row.get("sim_shield"):
                try:
                    b["shielded"] = float(row["sim_shield"])
                except ValueError:
                    pass
            if row.get("sim_noise"):
                try:
                    b["noise_ctrl"] = float(row["sim_noise"])
                except ValueError:
                    pass
            # Gate 3 style columns
            if row.get("sim_post_channel") and row.get("variant") in ("shielded", "noise_ctrl"):
                try:
                    b[str(row["variant"])] = float(row["sim_post_channel"])
                except ValueError:
                    pass
    return baselines


# ---------------------------------------------------------------------------
# Tier 1, Tier 2, Tier 3 (+ optional Demucs CLI) Purifier Implementations
# ---------------------------------------------------------------------------


def purify_ffmpeg_afftdn(in_wav: Path, out_wav: Path, ffmpeg_bin: Optional[str]) -> Tuple[Path, str]:
    """Tier 1: Telecom-grade adaptive FFT denoiser via FFmpeg afftdn filter."""
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found; cannot execute ffmpeg_afftdn purifier.")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    filter_spec = "afftdn=nf=-25"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(in_wav),
        "-af",
        filter_spec,
        "-ac",
        "1",
        "-ar",
        str(eu.SR_F5),
        "-acodec",
        "pcm_s16le",
        str(out_wav),
    ]
    subprocess.check_call(cmd)
    if not out_wav.exists() or out_wav.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg_afftdn failed to produce output WAV: {out_wav}")
    return out_wav, f"ffmpeg -af '{filter_spec}'"


def purify_noisereduce(in_wav: Path, out_wav: Path, stationary: bool) -> Tuple[Path, str]:
    """Tier 2: Classical spectral gating denoiser via noisereduce.reduce_noise."""
    try:
        import noisereduce as nr
    except ImportError as exc:
        raise RuntimeError(
            f"noisereduce is not installed ({exc}). Run `bash phase0/colab_setup.sh` to install it pin-safely."
        ) from exc

    import numpy as np

    audio, sr = eu.read_wav_float32(in_wav)
    sig_params = inspect.signature(nr.reduce_noise).parameters
    kwargs: Dict[str, Any] = {"y": audio.astype(np.float32), "sr": sr}
    if "stationary" in sig_params:
        kwargs["stationary"] = bool(stationary)
    if "use_torch" in sig_params:
        kwargs["use_torch"] = False

    denoised = nr.reduce_noise(**kwargs)
    denoised_1d = np.asarray(denoised, dtype=np.float32).squeeze()
    eu.write_wav_pcm16(out_wav, denoised_1d, sr)
    mode_label = "stationary=True" if stationary else "stationary=False (non-stationary)"
    return out_wav, f"noisereduce ({mode_label})"


def load_metricgan_enhancer(device: str):
    """Load SpeechBrain MetricGAN+ neural speech enhancement model (LocalStrategy.COPY)."""
    eu.apply_compat_shims()
    try:
        from speechbrain.inference.enhancement import SpectralMaskEnhancement
    except ImportError:
        from speechbrain.pretrained import SpectralMaskEnhancement  # type: ignore[no-redef]
    from speechbrain.utils.fetching import LocalStrategy

    METRICGAN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[MetricGAN+] Loading {METRICGAN_REPO} on {device} ...")
    return SpectralMaskEnhancement.from_hparams(
        source=METRICGAN_REPO,
        savedir=str(METRICGAN_CACHE_DIR),
        run_opts={"device": device},
        local_strategy=LocalStrategy.COPY,
    )


def purify_metricgan_plus(
    enhancer,
    in_wav: Path,
    out_wav: Path,
    tmp_dir: Path,
    ffmpeg_bin: Optional[str],
    device: str,
) -> Tuple[Path, str]:
    """Tier 3: Neural masking enhancement at MetricGAN+'s native 16 kHz sample rate."""
    import torch

    w16 = eu.convert_to_wav(in_wav, tmp_dir / f"mgan_in_{in_wav.stem}_16k.wav", eu.SR_ECAPA, ffmpeg_bin)
    arr_16k, _ = eu.read_wav_float32(w16)
    noisy_t = torch.from_numpy(arr_16k).unsqueeze(0).to(device)
    lengths_dev = torch.tensor([1.0], dtype=torch.float32, device=device)

    with torch.no_grad():
        try:
            enhanced_t = enhancer.enhance_batch(noisy_t, lengths=lengths_dev)
        except RuntimeError:
            enhanced_t = enhancer.enhance_batch(noisy_t, lengths=torch.tensor([1.0], dtype=torch.float32))

    enhanced_np = enhanced_t.squeeze().detach().cpu().numpy()
    eu.write_wav_pcm16(out_wav, enhanced_np, eu.SR_ECAPA)
    if not out_wav.exists() or out_wav.stat().st_size == 0:
        raise RuntimeError(f"MetricGAN+ failed to save enhanced WAV: {out_wav}")
    return out_wav, f"{METRICGAN_REPO} @ 16kHz"


def purify_demucs_cli(in_wav: Path, out_wav: Path, tmp_dir: Path, ffmpeg_bin: Optional[str]) -> Tuple[Path, str]:
    """Optional external CLI purifier — runs ONLY when user explicitly includes demucs_cli and binary exists."""
    demucs_bin = shutil.which("demucs")
    if not demucs_bin:
        raise RuntimeError(
            "Purifier 'demucs_cli' was requested, but 'demucs' executable is not installed on PATH. "
            "(Per workspace rules, Demucs is never auto-installed.)"
        )
    demucs_out = tmp_dir / "demucs_sep"
    subprocess.check_call(
        [demucs_bin, "--two-stems=vocals", "-o", str(demucs_out), str(in_wav)]
    )
    matches = list(demucs_out.rglob("vocals.wav"))
    if not matches:
        raise RuntimeError(f"demucs_cli completed but no vocals.wav was found under {demucs_out}")
    eu.convert_to_wav(matches[0], out_wav, eu.SR_F5, ffmpeg_bin)
    return out_wav, "demucs --two-stems=vocals"


def run_dry_run_checks(purifiers: List[str], nr_stationary: bool) -> None:
    """Verify purifier registry, xcorr alignment, and safe_pct_metric edge cases (zero & negative drops)."""
    import numpy as np

    print(
        f"[DRY RUN] Active purifier registry: {purifiers} | "
        f"noisereduce mode: {'stationary' if nr_stationary else 'non-stationary'}"
    )

    # Edge-case tests for recovery_pct / survival_pct via safe_pct_metric
    for bad_denom in (0.0, 0.02, -0.04):
        pct, status = eu.safe_pct_metric(0.03, bad_denom, min_abs_denom=0.05)
        if pct is not None or "too small" not in status:
            raise AssertionError(f"safe_pct_metric failed edge case denom={bad_denom}: got ({pct}, {status})")

    rec_pct, st = eu.safe_pct_metric(0.04, 0.16, min_abs_denom=0.05)
    if rec_pct is None or abs(rec_pct - 25.0) > 1e-5 or st != "OK":
        raise AssertionError(f"safe_pct_metric failed nominal case: got ({rec_pct}, {st})")

    # Alignment check with 20 ms denoiser framing delay
    sr = 24000
    shift = int(0.020 * sr)
    rng = np.random.default_rng(7)
    ref = (rng.standard_normal(sr).astype(np.float32)) * 0.2
    deg = np.concatenate([np.zeros(shift, dtype=np.float32), ref])
    _, _, lag_ms = eu.align_signals_xcorr(ref, deg, sr=sr, max_shift_ms=80.0)
    if abs(lag_ms - 20.0) > 0.1:
        raise AssertionError(f"align_signals_xcorr failed 20 ms shift check: got {lag_ms:.3f} ms")

    print("[DRY RUN] Self-tests passed: purifier registry, 20.0 ms xcorr alignment, and zero/negative drop guards.")


def print_gate4_summary_and_limitations(rows: List[Dict[str, Any]], dry_run: bool) -> None:
    if dry_run:
        print("\n[DRY RUN] Skipping neural downloads & F5-TTS/ECAPA inference (zero mock scores emitted).")
        print("[DRY RUN] Gate 4 purifier pipeline & manifest checks -> PASS")
        return

    shield_rows = [r for r in rows if r["variant"] == "shielded"]
    by_purifier: Dict[str, List[Dict[str, Any]]] = {}
    for r in shield_rows:
        by_purifier.setdefault(str(r["purifier"]), []).append(r)

    agg_table: List[List[str]] = []
    worst_purifier = "none"
    worst_recovery = -1e9

    for pur, p_rows in by_purifier.items():
        recs = [float(r["recovery_pct"]) for r in p_rows if isinstance(r.get("recovery_pct"), (int, float))]
        survs = [
            float(r["shield_survival_pct"])
            for r in p_rows
            if isinstance(r.get("shield_survival_pct"), (int, float))
        ]
        post_drops = [
            float(r["post_purifier_drop"])
            for r in p_rows
            if isinstance(r.get("post_purifier_drop"), (int, float))
        ]
        stois = [
            float(r["purified_stoi_vs_orig"])
            for r in p_rows
            if isinstance(r.get("purified_stoi_vs_orig"), (int, float))
        ]
        snrs = [
            float(r["purified_snr_vs_orig_db"])
            for r in p_rows
            if isinstance(r.get("purified_snr_vs_orig_db"), (int, float))
        ]

        mean_rec = (sum(recs) / len(recs)) if recs else None
        mean_surv = (sum(survs) / len(survs)) if survs else None
        mean_drop = sum(post_drops) / max(len(post_drops), 1)
        mean_stoi = (sum(stois) / len(stois)) if stois else None
        mean_snr = (sum(snrs) / len(snrs)) if snrs else None

        if mean_rec is not None and mean_rec > worst_recovery:
            worst_recovery = mean_rec
            worst_purifier = pur

        agg_table.append(
            [
                pur,
                str(len(p_rows)),
                eu.format_metric(mean_drop, "+.4f"),
                f"{mean_rec:.1f}%" if mean_rec is not None else "N/A (base drop < 0.05)",
                f"{mean_surv:.1f}%" if mean_surv is not None else "N/A (base drop < 0.05)",
                eu.format_metric(mean_stoi, ".4f"),
                eu.format_metric(mean_snr, ".2f"),
            ]
        )

    eu.print_ascii_table(
        title="=== Gate 4 Per-Purifier Shield Survival Summary (variant=shielded) ===",
        headers=[
            "purifier",
            "n_clips",
            "avg_post_drop",
            "avg_recovery_%",
            "avg_survival_%",
            "purified_STOI",
            "purified_SNR_dB",
        ],
        rows=agg_table,
        left_align_cols=1,
    )

    print("\n================ GATE 4 HONEST LIMITATION STATEMENT ================")
    for row in agg_table:
        print(
            f"  * Purifier '{row[0]}': attack recovery = {row[3]} | "
            f"shield survival = {row[4]} | post-purifier clone drop = {row[2]} | "
            f"purified speech STOI vs clean = {row[5]}"
        )
    if worst_recovery > -1e8:
        print(f"  Strongest Adaptive Attacker : {worst_purifier} ({worst_recovery:.1f}% speaker-similarity recovery)")
        if worst_recovery >= 50.0:
            print(
                "  Limitation Assessment       : VULNERABLE TO ADAPTIVE PURIFICATION (>= 50% recovery). "
                "Do not market passive audio perturbation as standalone protection against neural speech enhancers; "
                "pair with active challenge/safe-word or provenance layers."
            )
        elif worst_recovery >= 25.0:
            print(
                "  Limitation Assessment       : MODERATE PURIFIER RECOVERY (25%-50%). "
                "Mid-band (300-3400 Hz) placement prevented complete removal, but adaptive denoisers partially "
                "restored speaker similarity."
            )
        else:
            print(
                "  Limitation Assessment       : ROBUST AGAINST TESTED OFF-THE-SHELF DENOISERS (< 25% recovery). "
                "Because the perturbation occupies the 300-3400 Hz speech formant band, tested denoisers could not "
                "strip it without also degrading clean vocal formants."
            )
    else:
        print(
            "  Limitation Assessment       : Baseline unpurified shield drop was < 0.05 across speakers, so "
            "percentage recovery ratios were suppressed to avoid division-by-small-number distortion."
        )
    print("====================================================================")


def main() -> int:
    args = parse_args()
    eu.apply_compat_shims()
    eu.seed_everything(args.seed)

    import numpy as np
    import torch

    purifiers = parse_purifier_list(args.purifiers)
    variants_wanted = [args.input_variant]
    if args.include_noise_ctrl and "noise_ctrl" not in variants_wanted:
        variants_wanted.append("noise_ctrl")

    device = "cuda" if (torch.cuda.is_available() and not args.dry_run) else "cpu"
    ffmpeg_bin = eu.find_ffmpeg()
    nr_mode_str = "stationary" if args.nr_stationary else "non-stationary"

    print("=== Phase 0 Gate 4: 3-Tier Adaptive Purifier Survival Benchmark ===")
    print(f"Device       : {device} | Dry-run: {args.dry_run} | Seed: {args.seed}")
    print(f"Purifiers    : {', '.join(purifiers)} (noisereduce={nr_mode_str})")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    audio_out_dir = args.output_dir / "gate4_audio"
    audio_out_dir.mkdir(parents=True, exist_ok=True)

    known_speakers = discover_originals(args.orig_dir)
    baselines = load_optional_baselines(args.gate_baseline_csv)

    with tempfile.TemporaryDirectory(prefix="vax_gate4_") as tmp_str:
        tmp_dir = Path(tmp_str)

        if args.dry_run:
            run_dry_run_checks(purifiers=purifiers, nr_stationary=args.nr_stationary)
            if args.shielded_dir.exists():
                try:
                    inputs = discover_variant_inputs(args.shielded_dir, known_speakers, variants_wanted)
                except RuntimeError:
                    inputs = []
            else:
                inputs = []
            if not inputs:
                synth_dir = tmp_dir / "dryrun_shielded"
                synth_dir.mkdir(parents=True, exist_ok=True)
                rng = np.random.default_rng(args.seed)
                for spk, orig_p in sorted(known_speakers.items()):
                    w24 = eu.convert_to_wav(orig_p, tmp_dir / f"{spk}_orig24.wav", eu.SR_F5, ffmpeg_bin)
                    arr, sr = eu.read_wav_float32(w24)
                    noise = rng.standard_normal(len(arr)).astype(np.float32) * 0.005
                    for var in variants_wanted:
                        out_p = synth_dir / f"{spk}_real_{var}.wav"
                        eu.write_wav_pcm16(out_p, np.clip(arr + noise, -1.0, 1.0), sr)
                inputs = discover_variant_inputs(synth_dir, known_speakers, variants_wanted)
        else:
            inputs = discover_variant_inputs(args.shielded_dir, known_speakers, variants_wanted)

        orig_24k_map: Dict[str, Path] = {}
        for spk, orig_p in sorted(known_speakers.items()):
            orig_24k_map[spk] = eu.convert_to_wav(
                orig_p, audio_out_dir / f"{spk}_orig_24k.wav", eu.SR_F5, ffmpeg_bin
            )

        for item in inputs:
            spk = item["speaker"]
            var = item["variant"]
            item["unpurified_24k_wav"] = eu.convert_to_wav(
                item["path"], audio_out_dir / f"{spk}_{var}_unpurified_24k.wav", eu.SR_F5, ffmpeg_bin
            )

        # -----------------------------------------------------------------
        # STAGE A: Sequential Purification (MetricGAN+ isolated in VRAM)
        # -----------------------------------------------------------------
        print("\n=== Stage A: Running Purifiers on Input Reference Audio ===")
        purified_jobs: List[Dict[str, Any]] = []

        # 1. Non-GPU purifiers first (ffmpeg_afftdn, noisereduce, optional demucs_cli)
        for pur in purifiers:
            if pur == "metricgan_plus":
                continue
            if args.dry_run and pur == "noisereduce":
                try:
                    import noisereduce  # noqa: F401
                except ImportError:
                    print(
                        "[DRY RUN] 'noisereduce' not installed locally; skipping local execution "
                        "(installed pin-safely in Colab via colab_setup.sh)."
                    )
                    continue
            if args.dry_run and pur == "demucs_cli" and not shutil.which("demucs"):
                print("[DRY RUN] 'demucs' binary not installed locally; skipping optional demucs_cli.")
                continue

            for item in inputs:
                spk = item["speaker"]
                var = item["variant"]
                stem = item["path"].stem
                in_wav: Path = item["unpurified_24k_wav"]
                out_wav = audio_out_dir / f"{stem}_{pur}.wav"

                if pur == "ffmpeg_afftdn":
                    _, detail = purify_ffmpeg_afftdn(in_wav, out_wav, ffmpeg_bin)
                elif pur == "noisereduce":
                    _, detail = purify_noisereduce(in_wav, out_wav, stationary=args.nr_stationary)
                elif pur == "demucs_cli":
                    _, detail = purify_demucs_cli(in_wav, out_wav, tmp_dir, ffmpeg_bin)
                else:
                    raise ValueError(f"Unhandled purifier: {pur}")

                print(f"  [{pur}] {spk} ({var}) -> {out_wav.name} ({detail})")
                purified_jobs.append(
                    {
                        "speaker": spk,
                        "variant": var,
                        "purifier": pur,
                        "purifier_detail": detail,
                        "unpurified_wav": in_wav,
                        "purified_wav": out_wav,
                    }
                )

        # 2. Neural MetricGAN+ purifier in isolated GPU stage
        if "metricgan_plus" in purifiers:
            if args.dry_run:
                print(f"[DRY RUN] Skipping {METRICGAN_REPO} checkpoint download in --dry_run mode.")
            else:
                enhancer = load_metricgan_enhancer(device=device)
                for item in inputs:
                    spk = item["speaker"]
                    var = item["variant"]
                    stem = item["path"].stem
                    in_wav = item["unpurified_24k_wav"]
                    out_wav = audio_out_dir / f"{stem}_metricgan_plus.wav"
                    _, detail = purify_metricgan_plus(
                        enhancer, in_wav, out_wav, tmp_dir, ffmpeg_bin, device
                    )
                    print(f"  [metricgan_plus] {spk} ({var}) -> {out_wav.name} ({detail})")
                    purified_jobs.append(
                        {
                            "speaker": spk,
                            "variant": var,
                            "purifier": "metricgan_plus",
                            "purifier_detail": detail,
                            "unpurified_wav": in_wav,
                            "purified_wav": out_wav,
                        }
                    )
                del enhancer
                eu.free_vram(stage_label="Gate 4 Stage A (MetricGAN+)")

        # Compute aligned acoustic quality of every purified reference clip vs clean original speaker clip
        for job in purified_jobs:
            spk = job["speaker"]
            orig_arr, _ = eu.read_wav_float32(orig_24k_map[spk])
            pur_24k = eu.convert_to_wav(
                job["purified_wav"],
                tmp_dir / f"qual_{job['purified_wav'].stem}_24k.wav",
                eu.SR_F5,
                ffmpeg_bin,
            )
            pur_arr, _ = eu.read_wav_float32(pur_24k)
            job["quality_vs_orig"] = eu.compute_audio_quality(orig_arr, pur_arr, sr=eu.SR_F5)

        # -----------------------------------------------------------------
        # STAGE B (F5-TTS) & STAGE C (ECAPA-TDNN)
        # -----------------------------------------------------------------
        sim_orig_map: Dict[str, Optional[float]] = {}
        sim_unpur_map: Dict[Tuple[str, str], Optional[float]] = {}

        for spk in known_speakers:
            sim_orig_map[spk] = baselines.get(spk, {}).get("sim_orig")
            for var in variants_wanted:
                sim_unpur_map[(spk, var)] = baselines.get(spk, {}).get(var)

        if not args.dry_run:
            print(f"\n=== Stage B: Held-Out F5-TTS Cloner (nfe_step={args.nfe_step}) ===")
            tts = eu.load_f5tts_cloner(device=device)
            orig_clone_wavs: Dict[str, Path] = {}
            unpur_clone_wavs: Dict[Tuple[str, str], Path] = {}

            for spk, orig_p in sorted(known_speakers.items()):
                ref_txt = eu.read_sidecar_transcript(orig_p)
                if sim_orig_map.get(spk) is None:
                    c_orig = audio_out_dir / f"{spk}_orig_clone.wav"
                    print(f"[F5-TTS] Clean baseline clone for '{spk}' -> {c_orig.name}")
                    eu.clone_with_f5tts(tts, orig_24k_map[spk], c_orig, args.gen_text, ref_txt, args.nfe_step)
                    orig_clone_wavs[spk] = c_orig

            for item in inputs:
                spk = item["speaker"]
                var = item["variant"]
                ref_txt = eu.read_sidecar_transcript(known_speakers[spk])
                if sim_unpur_map.get((spk, var)) is None:
                    c_unp = audio_out_dir / f"{item['path'].stem}_unpurified_clone.wav"
                    print(f"[F5-TTS] Unpurified '{var}' clone for '{spk}' -> {c_unp.name}")
                    eu.clone_with_f5tts(
                        tts, item["unpurified_24k_wav"], c_unp, args.gen_text, ref_txt, args.nfe_step
                    )
                    unpur_clone_wavs[(spk, var)] = c_unp

            for job in purified_jobs:
                spk = job["speaker"]
                ref_txt = eu.read_sidecar_transcript(known_speakers[spk])
                c_pur = audio_out_dir / f"{job['purified_wav'].stem}_clone.wav"
                print(
                    f"[F5-TTS] Purified clone ({spk} | {job['variant']} | {job['purifier']}) -> {c_pur.name}"
                )
                eu.clone_with_f5tts(tts, job["purified_wav"], c_pur, args.gen_text, ref_txt, args.nfe_step)
                job["purified_clone_wav"] = c_pur

            del tts
            eu.free_vram(stage_label="Gate 4 Stage B (F5-TTS)")

            print("\n=== Stage C: Held-Out ECAPA-TDNN Speaker Verifier ===")
            classifier = eu.load_ecapa_verifier(device=device)
            orig_embs: Dict[str, Any] = {}
            for spk in sorted(known_speakers):
                orig_embs[spk] = eu.extract_ecapa_embedding(
                    classifier, orig_24k_map[spk], tmp_dir, ffmpeg_bin, device
                )
                if spk in orig_clone_wavs:
                    emb_c = eu.extract_ecapa_embedding(
                        classifier, orig_clone_wavs[spk], tmp_dir, ffmpeg_bin, device
                    )
                    sim_orig_map[spk] = eu.ecapa_cosine(orig_embs[spk], emb_c)

            for (spk, var), c_wav in unpur_clone_wavs.items():
                emb_u = eu.extract_ecapa_embedding(classifier, c_wav, tmp_dir, ffmpeg_bin, device)
                sim_unpur_map[(spk, var)] = eu.ecapa_cosine(orig_embs[spk], emb_u)

            for job in purified_jobs:
                spk = job["speaker"]
                emb_p = eu.extract_ecapa_embedding(
                    classifier, job["purified_clone_wav"], tmp_dir, ffmpeg_bin, device
                )
                job["sim_purified_clone"] = eu.ecapa_cosine(orig_embs[spk], emb_p)

            del classifier
            eu.free_vram(stage_label="Gate 4 Stage C (ECAPA-TDNN)")

        # -----------------------------------------------------------------
        # Step 4: Compile Per-Clip Results Table, CSV, & Limitation Report
        # -----------------------------------------------------------------
        rows: List[Dict[str, Any]] = []
        clip_table: List[List[str]] = []

        for job in purified_jobs:
            spk = job["speaker"]
            var = job["variant"]
            pur = job["purifier"]
            qual = job["quality_vs_orig"]

            sim_orig = sim_orig_map.get(spk)
            sim_unpur = sim_unpur_map.get((spk, var))
            sim_pur = job.get("sim_purified_clone")

            base_drop = (sim_orig - sim_unpur) if (sim_orig is not None and sim_unpur is not None) else None
            post_drop = (sim_orig - sim_pur) if (sim_orig is not None and sim_pur is not None) else None
            recovery_delta = (sim_pur - sim_unpur) if (sim_pur is not None and sim_unpur is not None) else None

            rec_pct, pct_status = eu.safe_pct_metric(recovery_delta, base_drop, min_abs_denom=0.05)
            surv_pct = (100.0 - rec_pct) if rec_pct is not None else None

            row: Dict[str, Any] = {
                "speaker": spk,
                "variant": var,
                "purifier": pur,
                "purifier_detail": job["purifier_detail"],
                "purified_wav": job["purified_wav"].name,
                "purified_lag_ms": round(float(qual["lag_ms"]), 3) if qual["lag_ms"] is not None else "",
                "purified_snr_vs_orig_db": round(float(qual["snr_db"]), 3) if qual["snr_db"] is not None else "",
                "purified_stoi_vs_orig": round(float(qual["stoi"]), 4) if qual["stoi"] is not None else "",
                "purified_rms_db_diff": round(float(qual["rms_db_diff"]), 3)
                if qual["rms_db_diff"] is not None
                else "",
                "sim_orig_clone": round(float(sim_orig), 5) if sim_orig is not None else "",
                "sim_unpurified_clone": round(float(sim_unpur), 5) if sim_unpur is not None else "",
                "sim_purified_clone": round(float(sim_pur), 5) if sim_pur is not None else "",
                "baseline_drop": round(float(base_drop), 5) if base_drop is not None else "",
                "post_purifier_drop": round(float(post_drop), 5) if post_drop is not None else "",
                "recovery_pct": round(float(rec_pct), 2) if rec_pct is not None else "",
                "shield_survival_pct": round(float(surv_pct), 2) if surv_pct is not None else "",
                "pct_status": pct_status,
            }
            rows.append(row)
            clip_table.append(
                [
                    spk,
                    var,
                    pur,
                    eu.format_metric(qual["snr_db"], ".2f"),
                    eu.format_metric(qual["stoi"], ".4f"),
                    eu.format_metric(sim_orig, ".4f"),
                    eu.format_metric(sim_unpur, ".4f"),
                    eu.format_metric(sim_pur, ".4f"),
                    f"{rec_pct:.1f}%" if rec_pct is not None else pct_status,
                    f"{surv_pct:.1f}%" if surv_pct is not None else "N/A",
                ]
            )

        if rows:
            eu.print_ascii_table(
                title="=== Gate 4 Detailed Purifier Evaluation Table ===",
                headers=[
                    "speaker",
                    "variant",
                    "purifier",
                    "SNR_orig",
                    "STOI_orig",
                    "sim_orig",
                    "sim_shield",
                    "sim_purif",
                    "recovery_%",
                    "survival_%",
                ],
                rows=clip_table,
                left_align_cols=3,
            )

            results_csv = args.output_dir / "gate4_results.csv"
            with results_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"Saved Gate 4 Results  : {results_csv.resolve()}")

        manifest_out = eu.write_run_manifest(
            output_dir=args.output_dir,
            script_name="phase0/gate4_denoiser_eval.py",
            args_dict=vars(args),
            extra={
                "purifiers_requested": purifiers,
                "noisereduce_mode": nr_mode_str,
                "variants_evaluated": variants_wanted,
                "num_purified_clips": len(rows),
            },
        )
        print(f"Saved Run Manifest    : {manifest_out.resolve()}")
        print_gate4_summary_and_limitations(rows=rows, dry_run=args.dry_run)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
