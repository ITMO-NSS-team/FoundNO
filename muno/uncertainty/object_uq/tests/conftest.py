from __future__ import annotations

import sys
from pathlib import Path

OBJECT_UQ_DIR = Path(__file__).resolve().parents[1]
UNCERTAINTY_DIR = OBJECT_UQ_DIR.parent
for _p in (str(UNCERTAINTY_DIR), str(OBJECT_UQ_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
