#!/usr/bin/env python3
"""Terminal Circuit Blueprint Inspector for arXiv:2611.26450 sparse patches."""
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from circuit_grafting.cli_inspector import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
