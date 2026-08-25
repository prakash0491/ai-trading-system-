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
    
    def generate_signal(
        self,
        chronos_forecast: Optional[dict],
        timesfm_forecast: Optional[dict],
        technical_indicators: dict,
        news_text: Optional[str] = None
    ) -> SignalResult:
        """
        Generate trading signal from all inputs
        
        Returns:
            SignalResult with signal and reasoning
        """
        # Compare forecasts
        comparison = self.comparator.compare(chronos_forecast, timesfm_forecast)
        
        # Get FinBERT sentiment if available
        finbert_result = None
        if self.finbert and news_text:
            finbert_result = self.finbert.analyze(news_text)
        
        # Determine signal
        signal, reason = self._determine_signal(
            comparison, technical_indicators, finbert_result
        )
        
        return SignalResult(
            signal=signal,
            reason=reason,
            system_confidence_score=comparison.get("system_confidence_score", 0.0),
            forecast_comparison=comparison,
            technical_indicators=technical_indicators,
            finbert_result=finbert_result,
            chronos_forecast=chronos_forecast,
            timesfm_forecast=timesfm_forecast
        )
    
    def _determine_signal(
        self,
        comparison: dict,
        technicals: dict,
        finbert: Optional[dict]
    ) -> tuple[str, str]:
        """Determine final signal from all inputs"""
        
        # Check if we have any forecast
        has_chronos = comparison["chronos_available"]
        has_timesfm = comparison["timesfm_available"]
        both_available = comparison["both_available"]
        
        if not has_chronos and not has_timesfm:
            return "NO_TRADE", "No forecast models available"
        
        # Check minimum confidence
        confidence = comparison.get("system_confidence_score", 0)
        if confidence < self.min_confidence:
            return "NO_TRADE", f"Low system confidence: {confidence:.2f} < {self.min_confidence}"
        
        # Get forecast bias - support single model
        if both_available:
            forecast_bias = self.comparator.get_trade_bias(comparison)
        elif has_chronos:
            # Single model: Chronos only
            direction = comparison.get("chronos_direction")
            if direction == "UP":
                forecast_bias = "LONG"
            elif direction == "DOWN":
                forecast_bias = "SHORT"
            else:
                forecast_bias = "NEUTRAL"
        elif has_timesfm:
            # Single model: TimesFM only
            direction = comparison.get("timesfm_direction")
            if direction == "UP":
                forecast_bias = "LONG"
            elif direction == "DOWN":
                forecast_bias = "SHORT"
            else:
                forecast_bias = "NEUTRAL"
        else:
            forecast_bias = "NEUTRAL"
        
        # Technical confirmation
        tech_bias = self._get_technical_bias(technicals)
        
        # FinBERT confirmation (if available)
        sentiment_bias = "NEUTRAL"
        if finbert and finbert.get("confidence", 0) > 0.5:
            score = finbert.get("sentiment_score", 0)
            if score > 0.3:
                sentiment_bias = "LONG"
            elif score < -0.3:
                sentiment_bias = "SHORT"
        
        # Combine signals
        reasons = []
        
        # Primary: forecast agreement
        if forecast_bias != "NEUTRAL":
            reasons.append(f"Forecast bias: {forecast_bias}")
        
        # Secondary: technical confirmation
        if tech_bias != "NEUTRAL":
            reasons.append(f"Technical bias: {tech_bias}")
        
        # Tertiary: sentiment
        if sentiment_bias != "NEUTRAL":
            reasons.append(f"Sentiment bias: {sentiment_bias}")
        
        # Decision logic
        if forecast_bias == "LONG" and tech_bias in ["LONG", "NEUTRAL"]:
            if sentiment_bias != "SHORT":  # Don't fight strong negative sentiment
                return "LONG", "; ".join(reasons)
        
        if forecast_bias == "SHORT" and tech_bias in ["SHORT", "NEUTRAL"]:
            if sentiment_bias != "LONG":  # Don't fight strong positive sentiment
                return "SHORT", "; ".join(reasons)
        
        # If forecast is NEUTRAL or conflicting, check technical + sentiment
        if forecast_bias == "NEUTRAL":
            if tech_bias == "LONG" and sentiment_bias in ["LONG", "NEUTRAL"]:
                return "LONG", "; ".join(reasons) + " (technical + sentiment)"
            if tech_bias == "SHORT" and sentiment_bias in ["SHORT", "NEUTRAL"]:
                return "SHORT", "; ".join(reasons) + " (technical + sentiment)"
        
        return "NO_TRADE", f"No clear signal. Forecast: {forecast_bias}, Technical: {tech_bias}, Sentiment: {sentiment_bias}. Confidence: {confidence:.2f}"
    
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