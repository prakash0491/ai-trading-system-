"""Forecast comparison and agreement analysis"""
import logging
from typing import Optional
import numpy as np

from app.config import get_settings

logger = logging.getLogger(__name__)


class ForecastComparator:
    """Compare forecasts from multiple models"""
    
    def __init__(self):
        self.settings = get_settings()
    
    def compare(
        self,
        chronos_forecast: Optional[dict],
        timesfm_forecast: Optional[dict]
    ) -> dict:
        """
        Compare two forecasts and compute agreement metrics
        
        Returns:
            Dictionary with comparison metrics
        """
        result = {
            "chronos_available": chronos_forecast is not None,
            "timesfm_available": timesfm_forecast is not None,
            "both_available": False,
            "forecast_agreement": "NONE",
            "direction_agreement": False,
            "forecast_difference_pct": None,
            "forecast_spread_pct": None,
            "chronos_direction": None,
            "timesfm_direction": None,
            "chronos_confidence": None,
            "timesfm_confidence": None,
            "combined_confidence": None,
            "system_confidence_score": 0.0
        }
        
        if not chronos_forecast and not timesfm_forecast:
            return result
        
        if chronos_forecast:
            result["chronos_direction"] = chronos_forecast.get("direction")
            result["chronos_confidence"] = chronos_forecast.get("confidence_score")
            result["chronos_price_change_pct"] = chronos_forecast.get("price_change_pct")
        
        if timesfm_forecast:
            result["timesfm_direction"] = timesfm_forecast.get("direction")
            result["timesfm_confidence"] = timesfm_forecast.get("confidence_score")
            result["timesfm_price_change_pct"] = timesfm_forecast.get("price_change_pct")
        
        if chronos_forecast and timesfm_forecast:
            result["both_available"] = True
            
            # Direction agreement
            chronos_dir = chronos_forecast.get("direction")
            timesfm_dir = timesfm_forecast.get("direction")
            result["direction_agreement"] = (chronos_dir == timesfm_dir)
            
            if result["direction_agreement"]:
                result["forecast_agreement"] = "FULL"
            else:
                result["forecast_agreement"] = "DIVERGENT"
            
            # Forecast difference (median final prices)
            chronos_final = chronos_forecast.get("median_final", 0)
            timesfm_final = timesfm_forecast.get("median_final", 0)
            last_price = chronos_forecast.get("last_price", timesfm_forecast.get("last_price", 1))
            
            if last_price > 0:
                result["forecast_difference_pct"] = float(
                    abs(chronos_final - timesfm_final) / last_price * 100
                )
                result["forecast_spread_pct"] = float(
                    (max(chronos_final, timesfm_final) - min(chronos_final, timesfm_final)) / last_price * 100
                )
            
            # Combined confidence score
            chronos_conf = chronos_forecast.get("confidence_score", 0)
            timesfm_conf = timesfm_forecast.get("confidence_score", 0)
            
            # Weight by direction agreement
            if result["direction_agreement"]:
                result["combined_confidence"] = (chronos_conf + timesfm_conf) / 2
                # Boost confidence when models agree
                result["system_confidence_score"] = min(1.0, result["combined_confidence"] * 1.2)
            else:
                result["combined_confidence"] = (chronos_conf + timesfm_conf) / 2
                # Reduce confidence when models disagree
                result["system_confidence_score"] = result["combined_confidence"] * 0.5
        
        elif chronos_forecast:
            result["system_confidence_score"] = chronos_forecast.get("confidence_score", 0) * 0.8
        
        elif timesfm_forecast:
            result["system_confidence_score"] = timesfm_forecast.get("confidence_score", 0) * 0.8
        
        return result
    
    def get_trade_bias(self, comparison: dict) -> str:
        """
        Determine trade bias from forecast comparison
        
        Returns: "LONG", "SHORT", or "NEUTRAL"
        """
        if not comparison["both_available"]:
            return "NEUTRAL"
        
        if comparison["forecast_agreement"] == "FULL":
            direction = comparison["chronos_direction"]
            if direction == "UP":
                return "LONG"
            elif direction == "DOWN":
                return "SHORT"
        
        return "NEUTRAL"


def create_comparator() -> ForecastComparator:
    """Factory function to create ForecastComparator"""
    return ForecastComparator()