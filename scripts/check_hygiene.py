#!/usr/bin/env python3
"""Repository hygiene verifier for archzkp.

Checks:
  1. Pure LF line endings (no CR / '\r' bytes) in all text files.
  2. Valid UTF-8 without UTF-8 BOM (EF BB BF).
  3. Zero leaked secrets / API tokens / private keys.
  4. Zero raw `assert(` calls in tests/cpp/*.cpp (must use ARCHZKP_CHECK).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import List, Tuple

SKIP_DIRS = {
    ".git",
    "build",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".venv",
    "venv",
    "node_modules",
    "references",
}

BINARY_EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".ico",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".bz2",
    ".xz",
    ".7z",
    ".bin",
    ".o",
    ".a",
    ".so",
    ".dll",
    ".exe",
    ".lib",
    ".obj",
    ".pyc",
    ".safetensors",
    ".azkp_model",
    ".azkp_tok",
}

# Built via concatenation so this script does not self-trigger on literal prefixes.
SECRET_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("AWS Access Key ID", re.compile(r"\bAK" + r"IA[0-9A-Z]{16}\b")),
    ("GitHub Classic PAT", re.compile(r"\bgh" + r"p_[A-Za-z0-9]{36}\b")),
    ("GitHub Fine-Grained PAT", re.compile(r"\bgithub_" + r"pat_[A-Za-z0-9_]{22,}\b")),
    ("OpenAI / Anthropic Secret Key", re.compile(r"\bsk-" + r"(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("HuggingFace Token", re.compile(r"\bhf_" + r"[A-Za-z0-9]{20,}\b")),
    ("Private Key Header", re.compile(r"-----BEGIN " + r"(?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
]

RAW_ASSERT_RE = re.compile(r"\bassert\s*\(")


def strip_cpp_comments_and_strings(src: str) -> str:
    """Remove C/C++ comments and string/char literals while preserving line numbers."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    if src[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                    continue
                if c == quote:
                    i += 1
                    break
                if c == "\n":
                    out.append("\n")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def iter_repo_files(root: Path) -> List[Path]:
    files: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fname in sorted(filenames):
            p = Path(dirpath) / fname
            if p.suffix.lower() in BINARY_EXTS:
                continue
            files.append(p)
    return files


def check_repo(root: Path) -> List[str]:
    errors: List[str] = []
    tests_cpp_dir = (root / "tests" / "cpp").resolve()

    for path in iter_repo_files(root):
        rel = path.relative_to(root).as_posix()
        try:
            raw = path.read_bytes()
        except OSError as exc:
            errors.append(f"{rel}: failed to read file: {exc}")
            continue

        # Skip binary files containing NUL bytes
        if b"\x00" in raw:
            continue

        # 1. UTF-8 without BOM
        if raw.startswith(b"\xef\xbb\xbf"):
            errors.append(f"{rel}: contains UTF-8 BOM (EF BB BF)")

        # 2. Pure LF (zero CR bytes)
        if b"\r" in raw:
            errors.append(f"{rel}: contains CR (\\r) line endings; pure LF required")

        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"{rel}: invalid UTF-8: {exc}")
            continue

        # 3. Secret / token leak scan
        for label, pat in SECRET_PATTERNS:
            for m in pat.finditer(text):
                line_no = text.count("\n", 0, m.start()) + 1
                errors.append(f"{rel}:{line_no}: potential secret leak ({label})")

        # 4. Zero raw `assert(` calls in tests/cpp/*.cpp
        if path.suffix == ".cpp" and path.resolve().parent == tests_cpp_dir:
            stripped = strip_cpp_comments_and_strings(text)
            for m in RAW_ASSERT_RE.finditer(stripped):
                line_no = stripped.count("\n", 0, m.start()) + 1
                errors.append(
                    f"{rel}:{line_no}: raw assert(...) found in C++ test; use ARCHZKP_CHECK(...) instead"
                )

    return errors


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify archzkp repository hygiene.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (default: parent of scripts/)",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not root.is_dir():
        print(f"ERROR: root directory does not exist: {root}", file=sys.stderr)
        return 2

    errors = check_repo(root)
    if errors:
        print(f"[FAIL] check_hygiene found {len(errors)} issue(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"[PASS] check_hygiene ({root}): pure LF, UTF-8 no-BOM, zero secrets, zero raw assert() in tests/cpp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
