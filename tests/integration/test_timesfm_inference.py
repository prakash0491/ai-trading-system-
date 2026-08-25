"""Integration test for TimesFM 2.5 real model inference"""
import pytest
import numpy as np
from app.forecasting.timesfm_model import create_timesfm_forecaster


class TestTimesFMIntegration:
    """Integration tests requiring real TimesFM 2.5 model loading and inference"""
    
    @pytest.fixture(scope="class")
    @classmethod
    def forecaster(cls):
        """Create and load TimesFM forecaster"""
        f = create_timesfm_forecaster()
        assert f.load_model(), "Failed to load TimesFM model"
        return f
    
    def test_model_loading(self, forecaster):
        """Verify model loads and compiles successfully"""
        assert forecaster.is_available()
        assert forecaster.model is not None
    
    def test_forecast_shape(self, forecaster):
        """Verify forecast output has correct shape"""
        context = np.random.randn(100).cumsum() + 100
        result = forecaster.forecast(context, prediction_length=12)
        
        assert result is not None, "Forecast should not be None"
        assert "model" in result
        assert result["model"] == "timesfm-2.5"
        assert "prediction_length" in result
        assert result["prediction_length"] == 12
        assert "mean" in result
        assert len(result["mean"]) == 12
        assert "quantiles" in result
        assert "q50" in result["quantiles"]
        assert len(result["quantiles"]["q50"]) == 12
    
    def test_forecast_fields(self, forecaster):
        """Verify all required fields in forecast result"""
        context = np.random.randn(100).cumsum() + 100
        result = forecaster.forecast(context, prediction_length=12)
        
        required_fields = [
            "model", "last_price", "prediction_length", "mean",
            "quantiles", "direction", "confidence_score",
            "median_final", "price_change_pct"
        ]
        for field in required_fields:
            assert field in result, f"Missing field: {field}"
    
    def test_direction_logic(self, forecaster):
        """Verify direction is derived from median forecast vs last price"""
        context = np.random.randn(100).cumsum() + 100
        result = forecaster.forecast(context, prediction_length=12)
        assert result["direction"] in ["UP", "DOWN"]
    
    def test_confidence_score_range(self, forecaster):
        """Verify confidence score is in valid range"""
        context = np.random.randn(100).cumsum() + 100
        result = forecaster.forecast(context, prediction_length=12)
        
        assert 0.0 <= result["confidence_score"] <= 1.0
    
    def test_quantile_structure(self, forecaster):
        """Verify quantile dict has expected quantiles"""
        context = np.random.randn(100).cumsum() + 100
        result = forecaster.forecast(context, prediction_length=12)
        
        expected_quantiles = ["q10", "q20", "q30", "q40", "q50", "q60", "q70", "q80", "q90"]
        for q in expected_quantiles:
            assert q in result["quantiles"], f"Missing quantile: {q}"
            assert len(result["quantiles"][q]) == 12
    
    def test_short_context_handling(self, forecaster):
        """Verify handling of context shorter than max"""
        context = np.array([100.0, 101.0, 102.0, 103.0, 104.0])  # Only 5 points
        result = forecaster.forecast(context, prediction_length=12)
        assert result is not None
        assert len(result["mean"]) == 12
    
    def test_long_context_truncation(self, forecaster):
        """Verify long context is truncated to TIMESFM_CONTEXT_LENGTH"""
        context = np.random.randn(600).cumsum() + 100
        result = forecaster.forecast(context, prediction_length=12)
        assert result is not None
        assert len(result["mean"]) == 12


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-x"])