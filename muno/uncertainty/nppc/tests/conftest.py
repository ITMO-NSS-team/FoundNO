"""Пути и фикстуры для тестов nppc (как uncertainty/tests/conftest.py)."""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import pytest

UNCERTAINTY_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = UNCERTAINTY_DIR.parents[1]
for _p in (str(PROJECT_ROOT), str(UNCERTAINTY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


@pytest.fixture(scope="module")
def tiny():
    from luno_torch.synthetic import SyntheticMuno

    with contextlib.redirect_stdout(io.StringIO()):
        return SyntheticMuno(seed=0)


@pytest.fixture()
def model_config():
    return {"n_dim": 3, "lifting_layers": 2, "projection_layers": 2}
