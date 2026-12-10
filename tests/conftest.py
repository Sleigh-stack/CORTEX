import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import cortex  # noqa: E402


@pytest.fixture(autouse=True)
def deterministic_seed():
    cortex.manual_seed(1234)
    np.random.seed(1234)
    yield


@pytest.fixture
def rng():
    return np.random.default_rng(7)
