from __future__ import annotations
"""Optimized Chronos-2 forecasting adapter with batch inference support"""
import logging
from typing import Optional, List, Dict, Tuple
import numpy as np

from app.config import get_settings

logger = logging.getLogger(__name__)


class ChronosForecaster:
    """Chronos-2 zero-shot forecasting adapter with batch inference support"""
    
    def __init__(self):
        self.settings = get_settings()
        self.pipeline: Optional[Chronos2Pipeline] = None
        self._loaded = False
        # Forecast cache: key = (tuple(context), prediction_length)
        self._cache: Dict[Tuple[Tuple[float, ...], int], dict] = {}
    
    def load_model(self) -> bool:
        """Load Chronos-2 model"""
        if self._loaded:
            return True
        
        try:
            import torch
            from chronos import Chronos2Pipeline
            logger.info(f"Loading Chronos-2 model: {self.settings.CHRONOS_MODEL} on {self.settings.CHRONOS_DEVICE}")
            
            self.pipeline = Chronos2Pipeline.from_pretrained(
                self.settings.CHRONOS_MODEL,
                device_map=self.settings.CHRONOS_DEVICE,
                dtype=torch.float32
            )
            
            self._loaded = True
            logger.info("Chronos-2 model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load Chronos-2 model: {e}")
            self._loaded = False
            return False
    
    def forecast(
        self,
        context: np.ndarray,
        prediction_length: Optional[int] = None
    ) -> Optional[dict]:
        """
        Generate forecast from context series (single)
        
        Args:
            context: Historical price series (numpy array)
            prediction_length: Number of steps to forecast
            
        Returns:
            Dictionary with forecast quantiles or None on failure
        """
        return self._forecast_single(context, prediction_length)
    
    def forecast_batch(
        self,
        contexts: List[np.ndarray],
        prediction_length: Optional[int] = None
    ) -> List[Optional[dict]]:
        """
        Generate forecasts for multiple contexts in batch
        
        Args:
            contexts: List of historical price series (numpy arrays)
            prediction_length: Number of steps to forecast
            
        Returns:
            List of forecast dictionaries (None for failed)
        """
        if not self._loaded and not self.load_model():
            return [None] * len(contexts)
        
        if prediction_length is None:
            prediction_length = self.settings.CHRONOS_PREDICTION_LENGTH
        
        if not contexts:
            return []
        
        try:
            # Check cache for each context
            results = [None] * len(contexts)
            uncached_indices = []
            uncached_contexts = []
            
            for i, context in enumerate(contexts):
                cache_key = self._make_cache_key(context, prediction_length)
                if cache_key in self._cache:
                    results[i] = self._cache[cache_key]
                else:
                    uncached_indices.append(i)
                    uncached_contexts.append(context)
            
            # Batch process uncached contexts
            if uncached_contexts:
                uncached_results = self._forecast_batch_uncached(uncached_contexts, prediction_length)
                
                # Store in cache and fill results
                for idx, result in zip(uncached_indices, uncached_results):
                    context = contexts[idx]
                    cache_key = self._make_cache_key(context, prediction_length)
                    if result is not None:
                        self._cache[cache_key] = result
                    results[idx] = result
            
            return results
            
        except Exception as e:
            logger.error(f"Chronos-2 batch forecast failed: {e}")
            return [None] * len(contexts)
    
    def _forecast_batch_uncached(
        self,
        contexts: List[np.ndarray],
        prediction_length: int
    ) -> List[Optional[dict]]:
        """Process a batch of uncached contexts"""
        try:
            import torch
            # Prepare tensors for batch inference
            context_tensors = []
            last_prices = []
            cache_keys = []
            
            for context in contexts:
                context = np.asarray(context).flatten()
                min_context = min(len(context), self.settings.CHRONOS_CONTEXT_LENGTH)
                context = context[-min_context:]
                
                cache_key = self._make_cache_key(context, prediction_length)
                cache_keys.append(cache_key)
                
                # Convert to 1D tensor (will be batched by pipeline)
                context_tensor = torch.tensor(context, dtype=torch.float32)
                context_tensors.append(context_tensor)
                last_prices.append(float(context[-1]))
            
            # Batch inference
            forecasts = self.pipeline.predict(
                inputs=context_tensors,
                prediction_length=prediction_length
            )
            
            # Process results
            results = []
            for i, (forecast, last_price, cache_key) in enumerate(zip(forecasts, last_prices, cache_keys)):
                result = self._process_forecast(forecast, last_price, prediction_length)
                if result is not None:
                    self._cache[cache_key] = result
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"Chronos-2 batch forecast failed: {e}")
            return [None] * len(contexts)
    
    def _forecast_single(
        self,
        context: np.ndarray,
        prediction_length: Optional[int] = None
    ) -> Optional[dict]:
        """Process a single context (uses cache)"""
        if not self._loaded and not self.load_model():
            return None
        
        if prediction_length is None:
            prediction_length = self.settings.CHRONOS_PREDICTION_LENGTH
        
        try:
            context = np.asarray(context).flatten()
            min_context = min(len(context), self.settings.CHRONOS_CONTEXT_LENGTH)
            context = context[-min_context:]
            
            # Check cache
            cache_key = self._make_cache_key(context, prediction_length)
            if cache_key in self._cache:
                return self._cache[cache_key]
            
            import torch
            # Single inference
            context_tensor = torch.tensor(context, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            forecast = self.pipeline.predict(
                inputs=context_tensor,
                prediction_length=prediction_length
            )
            
            result = self._process_forecast(forecast, float(context[-1]), prediction_length)
            
            if result is not None:
                cache_key = self._make_cache_key(context, prediction_length)
                self._cache[cache_key] = result
            
            return result
            
        except Exception as e:
            logger.error(f"Chronos-2 forecast failed: {e}")
            return None
    
    def _process_forecast(
        self,
        forecast: torch.Tensor,
        last_price: float,
        prediction_length: int
    ) -> Optional[dict]:
        """Process raw forecast tensor into result dict"""
        try:
            # forecast shape: [1, n_quantiles, prediction_length]
            quantile_forecasts = forecast[0].cpu().numpy()  # [1, n_quantiles, prediction_length]
            quantile_forecasts = quantile_forecasts[0]  # [n_quantiles, prediction_length]
            
            # Model quantiles
            model_quantiles = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 
                              0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]
            
            # Extract key quantiles
            quantiles = {}
            for i, q in enumerate(model_quantiles):
                if i < quantile_forecasts.shape[0]:
                    quantiles[f"q{int(q*100)}"] = quantile_forecasts[i].tolist()
            
            # Mean forecast
            mean_forecast = quantile_forecasts.mean(axis=0).tolist()
            
            # Std from q10 to q90
            q10_idx = 2   # 0.1
            q90_idx = 18  # 0.9
            if q90_idx < quantile_forecasts.shape[0] and q10_idx < quantile_forecasts.shape[0]:
                std_forecast = ((quantile_forecasts[q90_idx] - quantile_forecasts[q10_idx]) / 2.56).tolist()
            else:
                std_forecast = [0.0] * prediction_length
            
            # Direction
            median_forecast = quantiles.get("q50", mean_forecast)
            if isinstance(median_forecast, list):
                median_final = median_forecast[-1]
            else:
                median_final = median_forecast
            direction = "UP" if median_final > last_price else "DOWN"
            
            # Confidence
            forecast_spread = abs(median_final - last_price)
            avg_std = np.mean(std_forecast) if std_forecast else 1.0
            confidence_score = min(1.0, forecast_spread / (avg_std + 1e-8))
            
            return {
                "model": "chronos-2",
                "last_price": float(last_price),
                "prediction_length": prediction_length,
                "mean": mean_forecast,
                "std": std_forecast,
                "quantiles": quantiles,
                "direction": direction,
                "confidence_score": float(confidence_score),
                "median_final": float(median_final),
                "price_change_pct": float((median_final - last_price) / last_price * 100)
            }
            
        except Exception as e:
            logger.error(f"Forecast processing failed: {e}")
            return None
    
    def _make_cache_key(self, context: np.ndarray, prediction_length: int) -> Tuple[Tuple[float, ...], int]:
        """Create a cache key from context and prediction length"""
        # Use tuple of rounded context values for cache key
        # Round to 4 decimal places to avoid floating point issues
        context_tuple = tuple(round(float(x), 4) for x in context)
        return (context_tuple, prediction_length)
    
    def clear_cache(self):
        """Clear the forecast cache"""
        self._cache.clear()
    
    def is_available(self) -> bool:
        """Check if model is loaded and available"""
        return self._loaded


def create_chronos_forecaster() -> ChronosForecaster:
    """Factory function to create ChronosForecaster"""
    return ChronosForecaster()