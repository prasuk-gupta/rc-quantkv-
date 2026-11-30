"""Zip the code (not the data) for upload to Colab or Kaggle.

Results, virtualenvs and node_modules are excluded: the JSONL results alone are
over 100 MB and the GPU run regenerates them anyway. Checkpoints are included
only with --with-checkpoints, since a probe trained on one model is useless for
another.

    python scripts/pack_for_colab.py            # -> rc_quantkv_code.zip
"""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_DIRS = ["src", "scripts", "configs", "tests"]
INCLUDE_FILES = ["requirements.txt", "README.md"]
SKIP_DIR_NAMES = {"__pycache__", ".pytest_cache", ".venv", "node_modules", ".git", ".ipynb_checkpoints"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".docx", ".pdf"}


def iter_files(with_checkpoints: bool, with_notebooks: bool):
    dirs = list(INCLUDE_DIRS) + (["checkpoints"] if with_checkpoints else []) + (["notebooks"] if with_notebooks else [])
    for d in dirs:
        base = ROOT / d
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_dir() or any(part in SKIP_DIR_NAMES for part in path.parts):
                continue
            if path.suffix in SKIP_SUFFIXES:
                continue
            yield path
    for name in INCLUDE_FILES:
        if (ROOT / name).exists():
            yield ROOT / name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "rc_quantkv_code.zip"))
    ap.add_argument("--with-checkpoints", action="store_true", help="include trained probes")
    ap.add_argument("--with-notebooks", action="store_true", default=True)
    args = ap.parse_args()

    files = list(iter_files(args.with_checkpoints, args.with_notebooks))
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, Path("rc_quantkv") / path.relative_to(ROOT))
    size = os.path.getsize(args.out) / 1024
    print(f"{len(files)} files -> {args.out}  ({size:.0f} KB)")
    print("Everything unzips under rc_quantkv/, so in Colab: !unzip -q rc_quantkv_code.zip && %cd rc_quantkv")


if __name__ == "__main__":
    main()
