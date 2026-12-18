"""Tests run without network access, using local weights for model tests."""
import os

import pytest

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")


def pytest_configure(config):
    for marker in ("unit", "integration", "chronos", "timesfm", "model_loading"):
        config.addinivalue_line("markers", marker)


def pytest_collection_modifyitems(items):
    for item in items:
        path = item.path
        item.add_marker(pytest.mark.unit if path.parent.name == "unit" else pytest.mark.integration)
        if path.stem in {"test_chronos_inference", "test_result_equivalence", "test_timesfm_inference"}:
            item.add_marker(pytest.mark.model_loading)
            item.add_marker(pytest.mark.timesfm if "timesfm" in path.stem else pytest.mark.chronos)
