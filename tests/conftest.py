# -*- coding: utf-8 -*-
"""Make the strategy importable from tests without installing anything."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = ROOT / "user_data" / "strategies"

if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))
