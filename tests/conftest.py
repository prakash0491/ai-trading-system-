"""Pytest configuration for proper test isolation"""
import pytest

# Markers for test categorization
def pytest_configure(config):
    config.addinivalue_line("markers", "unit: Unit tests (fast, no external deps)")
    config.addinivalue_line("markers", "integration: Integration tests (requires models)")
    config.addinivalue_line("markers", "chronos: Chronos model tests")
    config.addinivalue_line("markers", "timesfm: TimesFM model tests")
    config.addinivalue_line("markers", "slow: Slow tests")
    config.addinivalue_line("markers", "model_loading: Tests that load ML models")

# Force sequential execution for model-loading tests
def pytest_collection_modifyitems(config, items):
    # Add markers based on test location
    for item in items:
        if "unit" in str(item.fspath):
            item.add_marker(pytest.mark.unit)
        elif "integration" in str(item.fspath):
            item.add_marker(pytest.mark.integration)
        
        if "chronos_inference" in str(item.fspath):
            item.add_marker(pytest.mark.chronos)
        elif "timesfm_inference" in str(item.fspath):
            item.add_marker(pytest.mark.timesfm)
        elif "backtest" in str(item.fspath) or "e2e_paper" in str(item.fspath):
            item.add_marker(pytest.mark.model_loading)