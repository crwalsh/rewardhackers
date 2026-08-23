#!/usr/bin/env python3
"""Generate generic synthetic prompts for activation analysis."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from activation_analysis.prompt_generation import main


if __name__ == "__main__":
    main()
