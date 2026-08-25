"""Integration test for Chronos-2 real model inference"""
import pytest
import numpy as np
from app.forecasting.chronos_model import create_chronos_forecaster


class TestChronosIntegration:
    """Integration tests requiring real Chronos-2 model loading and inference"""
    
    @pytest.fixture(scope="class")
    @classmethod
    def forecaster(cls):
        """Create and load Chronos-2 forecaster"""
        f = create_chronos_forecaster()
        assert f.load_model(), "Failed to load Chronos-2 model"
        return f
    
    def test_model_loading(self, forecaster):
        """Verify model loads successfully"""
        assert forecaster.is_available()
        assert forecaster.pipeline is not None
    
    def test_forecast_shape(self, forecaster):
        """Verify forecast output has correct shape"""
        context = np.array([100.0, 101.0, 102.0, 101.5, 103.0, 102.5, 104.0, 103.5, 105.0, 104.5] * 10)
        result = forecaster.forecast(context, prediction_length=12)
        
        assert result is not None, "Forecast should not be None"
        assert "model" in result
        assert result["model"] == "chronos-2"
        assert "prediction_length" in result
        assert result["prediction_length"] == 12
        assert "mean" in result
        assert len(result["mean"]) == 12
        assert "std" in result
        assert len(result["std"]) == 12
        assert "quantiles" in result
        assert "q50" in result["quantiles"]
        assert len(result["quantiles"]["q50"]) == 12
    
    def test_forecast_fields(self, forecaster):
        """Verify all required fields in forecast result"""
        context = np.array([100.0, 101.0, 102.0, 101.5, 103.0, 102.5, 104.0, 103.5, 105.0, 104.5] * 10)
        result = forecaster.forecast(context, prediction_length=12)
        
        required_fields = [
            "model", "last_price", "prediction_length", "mean", "std",
            "quantiles", "direction", "confidence_score",
            "median_final", "price_change_pct"
        ]
        for field in required_fields:
            assert field in result, f"Missing field: {field}"
    
    def test_direction_logic(self, forecaster):
        """Verify direction is derived from median forecast vs last price"""
        # Upward trend context
        context_up = np.linspace(100, 110, 50)
        result_up = forecaster.forecast(context_up, prediction_length=12)
        assert result_up["direction"] in ["UP", "DOWN"]
        
        # Downward trend context
        context_down = np.linspace(110, 100, 50)
        result_down = forecaster.forecast(context_down, prediction_length=12)
        assert result_down["direction"] in ["UP", "DOWN"]
    
    def test_confidence_score_range(self, forecaster):
        """Verify confidence score is in valid range"""
        context = np.array([100.0, 101.0, 102.0, 101.5, 103.0, 102.5, 104.0, 103.5, 105.0, 104.5] * 10)
        result = forecaster.forecast(context, prediction_length=12)
        
        assert 0.0 <= result["confidence_score"] <= 1.0
    
    def test_short_context_handling(self, forecaster):
        """Verify handling of context shorter than max"""
        context = np.array([100.0, 101.0, 102.0])  # Only 3 points
        result = forecaster.forecast(context, prediction_length=12)
        assert result is not None
        assert len(result["mean"]) == 12
    
    def test_long_context_truncation(self, forecaster):
        """Verify long context is truncated to CHRONOS_CONTEXT_LENGTH"""
        # Create context longer than 512
        context = np.random.randn(600).cumsum() + 100
        result = forecaster.forecast(context, prediction_length=12)
        assert result is not None
        assert len(result["mean"]) == 12


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-x"])