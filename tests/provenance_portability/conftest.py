"""Keep inherited offline lock isolation inside this reviewer's D: namespace."""

import tempfile
from pathlib import Path

import pytest

from contextvoice.config_paths import default_data_root


@pytest.fixture(scope="session")
def _offline_lock_root():
    root = default_data_root() / "runs/provenance-portability/test-locks"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="locks-", dir=root) as directory:
        yield Path(directory)
