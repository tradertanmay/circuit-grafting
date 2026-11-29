#!/usr/bin/env python3
"""CLI wrapper to generate docs/circuit_explorer.html from compiled .safetensors patches."""
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from circuit_grafting.visualizer import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
