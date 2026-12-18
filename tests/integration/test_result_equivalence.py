"""Chronos forecaster validity test - verifies both single and batch modes produce valid forecasts"""
import pytest
import time
import numpy as np
import pandas as pd
from datetime import datetime
import pytz

from app.forecasting.chronos_model import create_chronos_forecaster
from app.config import Settings


class TestChronosForecasterValidity:
    """Tests that Chronos forecaster produces valid forecasts in both single and batch modes"""
    
    def setup_method(self):
        self.forecaster = create_chronos_forecaster()
    
    def test_single_forecast_valid(self):
        """Single forecast produces valid result"""
        np.random.seed(42)
        context = np.random.randn(100).cumsum() + 1000
        
        result = self.forecaster.forecast(context)
        
        assert result is not None
        assert "model" in result
        assert result["model"] == "chronos-2"
        assert "direction" in result
        assert result["direction"] in ["UP", "DOWN"]
        assert "confidence_score" in result
        assert 0 <= result["confidence_score"] <= 1
        assert "median_final" in result
        assert "price_change_pct" in result
    
    def test_batch_forecast_valid(self):
        """Batch forecast produces valid results"""
        np.random.seed(42)
        contexts = [np.random.randn(100).cumsum() + 1000 for _ in range(10)]
        
        batch_results = self.forecaster.forecast_batch(contexts)
        
        assert len(batch_results) == 10
        for r in batch_results:
            assert r is not None
            assert "model" in r
            assert r["model"] == "chronos-2"
            assert "direction" in r
            assert r["direction"] in ["UP", "DOWN"]
            assert "confidence_score" in r
            assert 0 <= r["confidence_score"] <= 1
            assert "median_final" in r
            assert "price_change_pct" in r
    
    def test_cache_works(self):
        """Cache returns same result on second call"""
        np.random.seed(42)
        context = np.random.randn(100).cumsum() + 1000
        
        result1 = self.forecaster.forecast(context)
        result2 = self.forecaster.forecast(context)
        
        # Should be identical (from cache)
        assert result1["median_final"] == result2["median_final"]
        assert result1["direction"] == result2["direction"]
        assert result1["confidence_score"] == result2["confidence_score"]
    
    def test_batch_vs_sequential_consistency(self):
        """Batch and sequential forecasts produce reasonably similar results"""
        np.random.seed(42)
        contexts = [np.random.randn(100).cumsum() + 1000 for _ in range(5)]
        
        # Sequential
        sequential_results = []
        forecaster1 = create_chronos_forecaster()
        for ctx in contexts:
            r = forecaster1.forecast(ctx)
            assert r is not None
            sequential_results.append(r)
        
        # Batch
        forecaster2 = create_chronos_forecaster()
        batch_results = forecaster2.forecast_batch(contexts)
        
        # Verify both produce valid results
        assert len(batch_results) == len(sequential_results) == 5
        
        # Both should produce valid forecasts (direction may differ due to batch effects)
        reverse = create_chronos_forecaster().forecast_batch(contexts[::-1])
        for a, b in zip(batch_results, reversed(reverse)):
            np.testing.assert_allclose(a["quantiles"]["q50"], b["quantiles"]["q50"], rtol=1e-5)
        for seq, bat in zip(sequential_results, batch_results):
            assert seq is not None and bat is not None
            for key in ("q10", "q50", "q90"):
                np.testing.assert_allclose(seq["quantiles"][key], bat["quantiles"][key], rtol=1e-5, atol=1e-4)
            assert seq["direction"] == bat["direction"]
            assert bat["direction"] in ["UP", "DOWN"]
            assert 0 <= seq["confidence_score"] <= 1
            assert 0 <= bat["confidence_score"] <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])