"""Signal generation engine combining forecasts, technicals, and sentiment"""
import logging
from typing import Optional, Literal
from dataclasses import dataclass

from app.config import get_settings
from app.forecasting.comparator import ForecastComparator, create_comparator
from app.sentiment.finbert import FinBERTAnalyzer, create_finbert_analyzer

logger = logging.getLogger(__name__)


@dataclass
class SignalResult:
    """Result of signal generation"""
    signal: Literal["LONG", "SHORT", "NO_TRADE"]
    reason: str
    system_confidence_score: float
    forecast_comparison: dict
    technical_indicators: dict
    finbert_result: Optional[dict]
    chronos_forecast: Optional[dict]
    timesfm_forecast: Optional[dict]
    invalid: bool = False


class SignalEngine:
    """Generates trading signals from multiple inputs"""
    
    def __init__(self):
        self.settings = get_settings()
        self.comparator = create_comparator()
        self.finbert = create_finbert_analyzer() if self.settings.FINBERT_ENABLED else None
        
        # Thresholds
        self.min_confidence = 0.3  # Minimum system confidence to trade
        self.rsi_overbought = 70
        self.rsi_oversold = 30
        self.min_forecast_agreement = 0.5  # Minimum forecast difference %
    
    def generate_signal(self, chronos_forecast, timesfm_forecast, technical_indicators,
                        news_text=None, *, mode="CHRONOS_TIMESFM"):
        """Explicit ablation modes. Absence, disagreement or malformed input is a veto."""
        import numpy as np
        a = chronos_forecast if "CHRONOS" in mode else None
        b = timesfm_forecast if "TIMESFM" in mode else None
        tech = technical_indicators
        comparison = self.comparator.compare(None, None)

        def output(reason, trade=False, invalid=False):
            return SignalResult("LONG" if trade else "NO_TRADE", reason,
                                comparison["system_confidence_score"], comparison, tech, None, None if invalid else a, None if invalid else b, invalid)

        if mode == "CASH":
            return output("cash control")
        if mode == "TECHNICAL":
            return output("EMA control", tech.get("ema_crossover") == 1)
        if mode not in ("CHRONOS_ONLY", "TIMESFM_ONLY", "CHRONOS_TIMESFM",
                        "CHRONOS_TIMESFM_TECHNICAL"):
            return output("unknown strategy")
        if a is None and b is None:
            return output("No forecast models available")
        if ("CHRONOS" in mode and a is None) or ("TIMESFM" in mode and b is None):
            return output("missing required model", invalid=True)
        required = [v for v in (a, b) if v is not None]
        try:
            for fc in required:
                if not isinstance(fc, dict) or fc.get("prediction_length") != self.settings.FORECAST_HORIZON:
                    return output("invalid horizon", invalid=True)
                q = np.asarray([fc["quantiles"][key] for key in ("q10","q50","q90")], dtype=float)
                if (q.shape != (3, self.settings.FORECAST_HORIZON)
                        or not np.isfinite(q).all() or q.min() <= 0
                        or np.any(np.diff(q, axis=0) < 0) or q[2,-1] <= q[0,-1]
                        or fc["median_final"] != q[1,-1]
                        or fc["last_price"] != tech["close"] or not np.isfinite(tech["close"])
                        or tech["close"] <= 0 or not 0 <= fc["confidence_score"] <= 1):
                    return output("invalid or stale forecast", invalid=True)
            comparison = self.comparator.compare(a, b)
        except (KeyError, IndexError, TypeError, ValueError):
            return output("invalid forecast", invalid=True)
        if any(fc["direction"] != "UP" or fc["median_final"] <= tech["close"] for fc in required):
            return output("no unanimous upside")
        if comparison["system_confidence_score"] < self.min_confidence:
            return output("low signal strength")
        if mode.endswith("_TECHNICAL") and self._get_technical_bias(tech) == "SHORT":
            return output("technical veto")
        return output("eligible forecast", True)

    def _get_technical_bias(self, technicals: dict) -> str:
        """Determine bias from technical indicators"""
        if not technicals:
            return "NEUTRAL"
        
        rsi = technicals.get("rsi", 50)
        ema_crossover = technicals.get("ema_crossover", 0)
        price_vs_vwap = technicals.get("close", 0) - technicals.get("vwap", 0)
        
        # RSI extremes
        if rsi < self.rsi_oversold:
            return "LONG"
        if rsi > self.rsi_overbought:
            return "SHORT"
        
        # EMA crossover
        if ema_crossover > 0:
            return "LONG"
        if ema_crossover < 0:
            return "SHORT"
        
        # Price vs VWAP
        if price_vs_vwap > 0:
            return "LONG"
        if price_vs_vwap < 0:
            return "SHORT"
        
        return "NEUTRAL"


def create_signal_engine() -> SignalEngine:
    """Factory function to create SignalEngine"""
    return SignalEngine()