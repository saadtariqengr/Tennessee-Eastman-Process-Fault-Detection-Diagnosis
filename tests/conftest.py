import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.synthetic import make_synthetic_dataset  # noqa: E402


@pytest.fixture(scope="session")
def small_ds():
    return make_synthetic_dataset(n_runs=3, n_ff_runs=6, train_samples=60, test_samples=200)
