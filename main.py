"""Offline sandbox entrypoint for Cinderline Perps Desk (predicted-perps-week-01).

Runs under `python3 -P -s /bot/main.py` with no network and `env_secrets: false`.
Deterministically copies `/bot/PREDICTED.json` to `/output/PREDICTED.json`.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys

# Ensure repository root is importable even under Python's -P isolated-path flag.
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def main() -> int:
    bot_dir = Path(os.environ.get("MAKEFUN_BOT_DIR", _REPO_ROOT))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    src = bot_dir / "PREDICTED.json"
    dst = output_dir / "PREDICTED.json"
    try:
        shutil.copyfile(src, dst)
    except OSError as exc:
        print(f"Failed to copy PREDICTED.json from {src} to {dst}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
