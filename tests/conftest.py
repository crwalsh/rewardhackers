"""Make the project package importable without requiring an editable install."""

from __future__ import annotations

import sys
from pathlib import Path


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
TOOLKIT_SRC = Path(__file__).resolve().parents[1] / "realization_effect" / "src"
for path in (SRC_ROOT, TOOLKIT_SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
