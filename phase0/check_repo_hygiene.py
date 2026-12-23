#!/usr/bin/env python3
"""
Phase 0 Safety & Audit Utility: Automated Repo Hygiene, Secret, CLI Flag & LF Guard.

Pure-stdlib pre-push validator performing 5 non-destructive checks:
  1. Tracked files audit (`git ls-files`): blocks tracked audio (.ogg/.wav/.mp3/.m4a/.opus),
     credentials (kaggle.json, .env), model weights, or unintended outputs/ artifacts.
  2. Secret/token scan across tracked text files (HF, GitHub, OpenAI, AWS, Kaggle, PEM keys).
  3. Pure LF line-ending check (no CRLF `\\r\\n`) on all `.sh` scripts and `AGENTS.md`.
  4. Cross-check `README.md` CLI invocations and script paths against actual argparse flags
     and `--help` execution of `run_test.py` and `phase0/*.py`.
  5. `python -m py_compile` syntax validation + `MPLBACKEND="Agg"` guard check across all Python files.
"""

from __future__ import annotations

import os

# Mandatory headless Matplotlib guard BEFORE any other imports
os.environ["MPLBACKEND"] = "Agg"

import argparse
import ast
import json
import py_compile
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

FORBIDDEN_TRACKED_EXTS = {
    ".ogg",
    ".wav",
    ".mp3",
    ".m4a",
    ".opus",
    ".flac",
    ".ckpt",
    ".pt",
    ".pth",
    ".safetensors",
    ".pem",
    ".key",
}
FORBIDDEN_TRACKED_NAMES = {"kaggle.json", ".env", "id_rsa", "id_ed25519"}
MAX_TRACKED_FILE_BYTES = 1_000_000  # 1 MB guard

# Constructed cleanly so this file never triggers its own secret scanner
SECRET_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("HuggingFace Token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("GitHub Token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{25,}\b")),
    ("GitHub Fine-Grained PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b")),
    ("OpenAI / API Secret Key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{25,}\b")),
    ("AWS Access Key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Slack Token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b")),
    ("Kaggle API Key JSON", re.compile(r'"key"\s*:\s*"[0-9a-f]{32}"')),
    (
        "Private Key PEM Header",
        re.compile("-----BEGIN " + r"(?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit repository hygiene: tracked leaks, secrets, LF line endings, README CLI flags, and py_compile."
    )
    parser.add_argument(
        "--repo_root",
        type=Path,
        default=Path("."),
        help="Path to repository root (default: current directory).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 on warnings as well as errors.",
    )
    parser.add_argument(
        "--json_out",
        type=Path,
        default=None,
        help="Optional path to save structured JSON hygiene audit report.",
    )
    return parser.parse_args()


def get_tracked_files(repo_root: Path) -> List[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def check_1_tracked_files(repo_root: Path, tracked: List[str]) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []

    for rel in tracked:
        p = Path(rel)
        name_low = p.name.lower()
        ext_low = p.suffix.lower()

        if name_low in FORBIDDEN_TRACKED_NAMES or name_low.startswith(".env."):
            errors.append(f"Forbidden credential/config file is tracked in Git: '{rel}'")
        if ext_low in FORBIDDEN_TRACKED_EXTS:
            errors.append(f"Forbidden audio/model/key binary ({ext_low}) is tracked in Git: '{rel}'")

        parts_low = [pt.lower() for pt in p.parts]
        if parts_low and parts_low[0] == "data" and p.name != ".gitkeep":
            errors.append(f"Unintended file under data/ is tracked in Git: '{rel}'")
        if parts_low and parts_low[0] == "outputs" and p.name != ".gitkeep":
            errors.append(f"Unintended artifact under outputs/ is tracked in Git: '{rel}'")
        if parts_low and parts_low[0] == "pretrained_models":
            errors.append(f"Model cache file under pretrained_models/ is tracked in Git: '{rel}'")

        full_p = repo_root / p
        if full_p.is_file():
            sz = full_p.stat().st_size
            if sz > MAX_TRACKED_FILE_BYTES:
                warnings.append(f"Large tracked file ({sz / 1024:.1f} KB > 1000 KB): '{rel}'")

    return errors, warnings


def check_2_secret_scan(repo_root: Path, tracked: List[str]) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []

    for rel in tracked:
        full_p = repo_root / rel
        if not full_p.is_file():
            continue
        try:
            raw = full_p.read_bytes()
        except OSError as exc:
            warnings.append(f"Could not read tracked file '{rel}': {exc}")
            continue
        if b"\x00" in raw:
            continue  # Skip binary blobs
        text = raw.decode("utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), start=1):
            for label, pattern in SECRET_PATTERNS:
                if pattern.search(line):
                    errors.append(f"Potential {label} detected in '{rel}:{line_no}'")

    return errors, warnings


def check_3_lf_endings(repo_root: Path, tracked: List[str]) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []

    lf_targets: Set[Path] = set()
    agents_md = repo_root / "AGENTS.md"
    if agents_md.exists():
        lf_targets.add(agents_md)

    for rel in tracked:
        if rel.endswith(".sh") or rel == "AGENTS.md":
            lf_targets.add(repo_root / rel)
    for sh_p in (repo_root / "phase0").glob("*.sh"):
        lf_targets.add(sh_p)

    for target in sorted(lf_targets):
        if not target.is_file():
            continue
        rel_str = target.relative_to(repo_root).as_posix()
        raw = target.read_bytes()
        crlf_count = raw.count(b"\r\n")
        cr_only = raw.count(b"\r") - crlf_count
        if crlf_count > 0 or cr_only > 0:
            errors.append(
                f"CRLF/CR line endings found in '{rel_str}' (crlf={crlf_count}, cr={cr_only}); pure LF is required."
            )

    gitattr = repo_root / ".gitattributes"
    if gitattr.is_file():
        attr_txt = gitattr.read_text(encoding="utf-8", errors="replace")
        if "*.sh" not in attr_txt or "eol=lf" not in attr_txt:
            warnings.append(".gitattributes does not enforce '*.sh text eol=lf'.")
        if "AGENTS.md" not in attr_txt:
            warnings.append(".gitattributes does not enforce 'AGENTS.md text eol=lf'.")
    else:
        warnings.append("Missing .gitattributes file for LF enforcement.")

    return errors, warnings


def extract_argparse_flags(py_path: Path) -> Tuple[bool, Set[str]]:
    """
    Extract all `--flag` option strings registered via `add_argument(...)` in `py_path`
    using Python's AST (plus built-in `-h` / `--help` when argparse is used).
    Returns (has_cli_parser, flag_set).
    """
    source = py_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_path))
    flags: Set[str] = set()
    has_parser = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "ArgumentParser":
                has_parser = True
            elif node.func.attr == "add_argument":
                has_parser = True
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        val = arg.value.strip()
                        if val.startswith("-"):
                            flags.add(val)
    if has_parser:
        flags.update({"-h", "--help"})
    return has_parser, flags


def extract_readme_commands(readme_text: str) -> List[Tuple[int, str, List[str]]]:
    """
    Find every invocation of `run_test.py` or `phase0/<script>.py` in README.md and return
    `(line_number, script_rel_path, passed_option_flags)`.
    Unwraps Colab `get_ipython().system("...")` and `!` shell wrappers and splits chained
    shell commands on `&&`, `||`, and `;`.
    """
    invocations: List[Tuple[int, str, List[str]]] = []
    sys_call_re = re.compile(r'get_ipython\(\)\.system\(\s*([\'"])(.*?)\1\s*\)')

    for line_no, raw_line in enumerate(readme_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        candidate_shells: List[str] = []
        m = sys_call_re.search(line)
        if m:
            candidate_shells.append(m.group(2))
        elif "python" in line and ("phase0/" in line or "run_test.py" in line):
            cleaned = line.lstrip("!").strip()
            # Ignore inline markdown prose lines that are not shell invocations
            if not cleaned.startswith(("-", "*", ">", "|")):
                candidate_shells.append(cleaned)

        for shell_cmd in candidate_shells:
            segments = re.split(r"\s*(?:&&|\|\||;)\s*", shell_cmd)
            for seg in segments:
                seg_clean = seg.strip().strip("()")
                if "python" not in seg_clean:
                    continue
                try:
                    tokens = shlex.split(seg_clean, posix=True)
                except ValueError:
                    tokens = seg_clean.split()

                script_idx: Optional[int] = None
                script_rel: Optional[str] = None
                for idx, tok in enumerate(tokens):
                    norm_tok = tok.lstrip("./")
                    if norm_tok == "run_test.py" or (
                        norm_tok.startswith("phase0/") and norm_tok.endswith(".py")
                    ):
                        script_idx = idx
                        script_rel = norm_tok
                        break

                if script_idx is not None and script_rel is not None:
                    passed_flags: List[str] = []
                    for tok in tokens[script_idx + 1 :]:
                        if tok.startswith("--"):
                            flag_name = tok.split("=", 1)[0]
                            passed_flags.append(flag_name)
                        elif tok.startswith("-") and len(tok) > 1 and not tok[1].isdigit():
                            passed_flags.append(tok)
                    invocations.append((line_no, script_rel, passed_flags))

    return invocations


def check_4_readme_cli_consistency(repo_root: Path) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []

    readme_path = repo_root / "README.md"
    if not readme_path.is_file():
        errors.append("README.md is missing from repository root.")
        return errors, warnings

    readme_text = readme_path.read_text(encoding="utf-8")

    # 1. Check all `phase0/<file>` references mentioned anywhere in README.md exist on disk
    ref_matches = set(re.findall(r"\bphase0/[A-Za-z0-9_]+\.(?:py|sh)\b", readme_text))
    for ref in sorted(ref_matches):
        if not (repo_root / ref).is_file():
            errors.append(f"README.md references missing file '{ref}'.")

    # 2. Build flag registry and verify `--help` exits 0 for every CLI script
    script_paths: List[Path] = []
    if (repo_root / "run_test.py").is_file():
        script_paths.append(repo_root / "run_test.py")
    script_paths.extend(sorted((repo_root / "phase0").glob("*.py")))

    flag_registry: Dict[str, Set[str]] = {}
    cli_scripts: Set[str] = set()
    for sp in script_paths:
        rel = sp.relative_to(repo_root).as_posix()
        has_cli, flags = extract_argparse_flags(sp)
        flag_registry[rel] = flags
        if has_cli:
            cli_scripts.add(rel)
            proc = subprocess.run(
                [sys.executable, str(sp), "--help"],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                errors.append(f"`python {rel} --help` failed with exit code {proc.returncode}: {proc.stderr.strip()}")

    # 3. Cross-check every README command invocation against registered argparse flags
    invocations = extract_readme_commands(readme_text)
    if not invocations:
        warnings.append("No Python CLI command invocations were detected in README.md.")

    for line_no, script_rel, passed_flags in invocations:
        if script_rel not in flag_registry:
            errors.append(f"README.md:{line_no} invokes missing script '{script_rel}'.")
            continue
        known_flags = flag_registry[script_rel]
        for fl in passed_flags:
            if fl not in known_flags:
                errors.append(
                    f"README.md:{line_no} passes unknown flag '{fl}' to '{script_rel}' "
                    f"(valid flags: {sorted(known_flags)})."
                )

    # 4. Warn if any phase0/*.py CLI script is undocumented in README.md
    for cli_rel in sorted(cli_scripts):
        if cli_rel.startswith("phase0/") and cli_rel not in ref_matches:
            warnings.append(f"CLI script '{cli_rel}' is not mentioned in README.md.")

    return errors, warnings


def check_5_py_compile_and_mpl_guard(repo_root: Path) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []

    py_files: List[Path] = []
    if (repo_root / "run_test.py").is_file():
        py_files.append(repo_root / "run_test.py")
    py_files.extend(sorted((repo_root / "phase0").glob("*.py")))

    heavy_modules = {"matplotlib", "torch", "torchaudio", "transformers", "speechbrain", "f5_tts", "noisereduce"}

    for py_p in py_files:
        rel = py_p.relative_to(repo_root).as_posix()
        try:
            py_compile.compile(str(py_p), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"py_compile failed for '{rel}': {exc.msg}")
            continue

        # Enforce AGENTS.md Rule #2 (MPLBACKEND='Agg' before heavy imports) on all phase0/*.py scripts
        if rel.startswith("phase0/"):
            src = py_p.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_p))
            mpl_set_lineno: Optional[int] = None
            earliest_heavy_lineno: Optional[int] = None

            for node in tree.body:
                if isinstance(node, ast.Assign):
                    seg = ast.get_source_segment(src, node) or ""
                    if "MPLBACKEND" in seg and "Agg" in seg and mpl_set_lineno is None:
                        mpl_set_lineno = node.lineno
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        root_mod = alias.name.split(".")[0]
                        if root_mod in heavy_modules and earliest_heavy_lineno is None:
                            earliest_heavy_lineno = node.lineno
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root_mod = node.module.split(".")[0]
                    if root_mod in heavy_modules and earliest_heavy_lineno is None:
                        earliest_heavy_lineno = node.lineno

            if mpl_set_lineno is None:
                errors.append(f"'{rel}' is missing top-level `os.environ[\"MPLBACKEND\"] = \"Agg\"`.")
            elif earliest_heavy_lineno is not None and mpl_set_lineno > earliest_heavy_lineno:
                errors.append(
                    f"'{rel}' sets MPLBACKEND on line {mpl_set_lineno} AFTER heavy import on line {earliest_heavy_lineno}."
                )

    return errors, warnings


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    if not (repo_root / ".git").exists():
        print(f"[ERROR] --repo_root is not a Git repository: {repo_root}")
        return 1

    tracked = get_tracked_files(repo_root)

    checks = [
        ("1. Tracked Files Leak Audit", lambda: check_1_tracked_files(repo_root, tracked)),
        ("2. Secret & Token Pattern Scan", lambda: check_2_secret_scan(repo_root, tracked)),
        ("3. Pure LF Line-Ending Guard (.sh & AGENTS.md)", lambda: check_3_lf_endings(repo_root, tracked)),
        ("4. README.md vs CLI Flag Cross-Check", lambda: check_4_readme_cli_consistency(repo_root)),
        ("5. Syntax (py_compile) & MPLBACKEND Guard", lambda: check_5_py_compile_and_mpl_guard(repo_root)),
    ]

    all_errors: List[str] = []
    all_warnings: List[str] = []
    report_sections: List[Dict[str, Any]] = []

    print(f"=== VaxMedia Repo Hygiene Audit ({repo_root}) ===")
    print(f"Tracked Git files : {len(tracked)} | Strict mode: {args.strict}\n")

    for title, fn in checks:
        errs, warns = fn()
        all_errors.extend(errs)
        all_warnings.extend(warns)
        status = "FAIL" if errs else ("WARN" if warns else "PASS")
        print(f"[{status}] {title}")
        for e in errs:
            print(f"   ERROR   : {e}")
        for w in warns:
            print(f"   WARNING : {w}")
        report_sections.append({"check": title, "status": status, "errors": errs, "warnings": warns})

    passed = (len(all_errors) == 0) and (not args.strict or len(all_warnings) == 0)
    overall = "PASS" if passed else "FAIL"

    print(f"\n=== Hygiene Summary: {overall} ({len(all_errors)} error(s), {len(all_warnings)} warning(s)) ===")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "repo_root": str(repo_root),
            "strict": args.strict,
            "tracked_file_count": len(tracked),
            "overall_status": overall,
            "error_count": len(all_errors),
            "warning_count": len(all_warnings),
            "checks": report_sections,
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON Audit  : {args.json_out.resolve()}")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
