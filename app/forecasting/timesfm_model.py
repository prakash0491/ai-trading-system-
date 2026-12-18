from __future__ import annotations
"""TimesFM 2.5 forecasting adapter"""
import logging
from typing import Optional
import numpy as np

from app.config import get_settings

logger = logging.getLogger(__name__)


class TimesFMForecaster:
    """TimesFM 2.5 zero-shot forecasting adapter"""
    
    def __init__(self):
        self.settings = get_settings()
        self.model: Optional[TimesFM_2p5_200M_torch] = None
        self._loaded = False
    
    def load_model(self) -> bool:
        """Load TimesFM model"""
        if self._loaded:
            return True
        
        try:
            from timesfm import TimesFM_2p5_200M_torch, ForecastConfig
            logger.info(f"Loading TimesFM model on {self.settings.TIMESFM_DEVICE}")
            
            # TimesFM checkpoint (must match TimesFM_2p5_200M_torch class)
            checkpoint = "google/timesfm-2.5-200m-pytorch"
            
            self.model = TimesFM_2p5_200M_torch(
                checkpoint=checkpoint,
                device=self.settings.TIMESFM_DEVICE,
                dtype="float32"
            )
            
            # Compile model with forecast config
            config = ForecastConfig(
                max_context=self.settings.TIMESFM_CONTEXT_LENGTH,
                max_horizon=self.settings.TIMESFM_PREDICTION_LENGTH,
                use_continuous_quantile_head=True,
            )
            self.model.compile(config)
            
            self._loaded = True
            logger.info("TimesFM model loaded and compiled successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load TimesFM model: {e}")
            self._loaded = False
            return False
    
    def forecast(
        self,
        context: np.ndarray,
        prediction_length: Optional[int] = None
    ) -> Optional[dict]:
        """
        Generate forecast from context series
        
        Args:
            context: Historical price series (numpy array)
            prediction_length: Number of steps to forecast
            
        Returns:
            Dictionary with forecast quantiles or None on failure
        """
        if not self._loaded and not self.load_model():
            return None
        
        if prediction_length is None:
            prediction_length = self.settings.TIMESFM_PREDICTION_LENGTH
        
        try:
            # Ensure context is 1D array
            context = np.asarray(context).flatten()
            
            # Need minimum context length
            min_context = min(len(context), self.settings.TIMESFM_CONTEXT_LENGTH)
            context = context[-min_context:]
            
            # TimesFM expects list of contexts
            contexts = [context]
            
            # Generate forecast
            # Returns: (point_forecasts, quantile_forecasts)
            # point_forecasts: [batch, prediction_length]
            # quantile_forecasts: [batch, prediction_length, n_quantiles]
            point_forecasts, quantile_forecasts = self.model.forecast(
                horizon=prediction_length,
                inputs=contexts
            )
            
            # Extract results for first (only) batch
            point = point_forecasts[0].tolist()  # [prediction_length]
            quantiles = quantile_forecasts[0]    # [prediction_length, n_quantiles]
            
            # Quantiles from continuous quantile head (0.1 to 0.9 by 0.1)
            quantile_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
            quantile_dict = {}
            for i, q in enumerate(quantile_values):
                if i < quantiles.shape[1]:
                    quantile_dict[f"q{int(q*100)}"] = quantiles[:, i].tolist()
            
            last_price = context[-1]
            median_forecast = quantile_dict.get("q50", point)
            direction = "UP" if median_forecast[-1] > last_price else "DOWN"
            
            # Confidence based on forecast spread
            forecast_spread = abs(median_forecast[-1] - last_price)
            # Approximate std from quantiles
            q10 = quantile_dict.get("q10", median_forecast)
            q90 = quantile_dict.get("q90", median_forecast)
            approx_std = np.mean(np.abs(np.array(q90) - np.array(q10))) / 2.56  # Rough conversion
            confidence_score = min(1.0, forecast_spread / (approx_std + 1e-8))
            
            return {
                "model": "timesfm-2.5",
                "last_price": float(last_price),
                "prediction_length": prediction_length,
                "mean": point,
                "quantiles": quantile_dict,
                "direction": direction,
                "confidence_score": float(confidence_score),
                "median_final": float(median_forecast[-1]),
                "price_change_pct": float((median_forecast[-1] - last_price) / last_price * 100)
            }
            
        except Exception as e:
            logger.error(f"TimesFM forecast failed: {e}")
            return None
    
    def is_available(self) -> bool:
        """Check if model is loaded and available"""
        return self._loaded


def create_timesfm_forecaster() -> TimesFMForecaster:
    """Factory function to create TimesFMForecaster"""
    return TimesFMForecaster()