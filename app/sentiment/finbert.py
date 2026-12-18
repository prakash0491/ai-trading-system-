from __future__ import annotations
"""FinBERT sentiment analysis adapter"""
import logging
from typing import Optional, Literal

from app.config import get_settings

logger = logging.getLogger(__name__)


class FinBERTAnalyzer:
    """FinBERT financial sentiment analysis"""
    
    def __init__(self):
        self.settings = get_settings()
        self.tokenizer = None
        self.model = None
        self._loaded = False
        self.labels = []
    
    def load_model(self) -> bool:
        """Load FinBERT model"""
        if self._loaded:
            return True
        
        if not self.settings.FINBERT_ENABLED:
            logger.info("FinBERT disabled in configuration")
            return False
        
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            import torch
            import torch.nn.functional as F
            logger.info(f"Loading FinBERT model: {self.settings.FINBERT_MODEL} on {self.settings.FINBERT_DEVICE}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.settings.FINBERT_MODEL)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.settings.FINBERT_MODEL
            ).to(self.settings.FINBERT_DEVICE)
            
            self.labels = [self.model.config.id2label[i].lower() for i in range(3)]
            if set(self.labels) != {"positive", "negative", "neutral"}:
                raise ValueError("Unknown sentiment labels")
            self.model.eval()
            self._loaded = True
            logger.info("FinBERT model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load FinBERT model: {e}")
            self._loaded = False
            return False
    
    def analyze(self, text: str) -> Optional[dict]:
        """
        Analyze sentiment of financial text
        
        Returns:
            Dictionary with sentiment scores or None on failure
        """
        if not self._loaded and not self.load_model():
            return None
        
        if not text or not text.strip():
            return self._empty_result("Empty text")
        
        try:
            import torch
            import torch.nn.functional as F
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.settings.FINBERT_DEVICE)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = F.softmax(outputs.logits, dim=-1)
                probs = probs.cpu().numpy()[0]
            
            return self._decode(probs)

        except Exception as e:
            logger.error(f"FinBERT analysis failed: {e}")
            return None
    
    def _decode(self, probs):
        # Get predicted label
        pred_idx = probs.argmax()
        sentiment = self.labels[pred_idx]
        confidence = float(probs[pred_idx])
        
        # Map to numerical score: -1 (negative) to +1 (positive)
        score_map = {"negative": -1.0, "neutral": 0.0, "positive": 1.0}
        sentiment_score = score_map[sentiment]
        
        return {
            "sentiment": sentiment,
            "sentiment_score": sentiment_score,
            "confidence": confidence,
            "probabilities": dict(zip(self.labels, map(float, probs), strict=True)),
            "model": "finbert"
        }
        

    def analyze_batch(self, texts: list[str]) -> list[Optional[dict]]:
        """Analyze multiple texts"""
        return [self.analyze(text) for text in texts]
    
    def _empty_result(self, reason: str) -> dict:
        return {
            "sentiment": "neutral",
            "sentiment_score": 0.0,
            "confidence": 0.0,
            "probabilities": {"negative": 0.0, "neutral": 1.0, "positive": 0.0},
            "model": "finbert",
            "note": reason
        }
    
    def is_available(self) -> bool:
        """Check if model is loaded and available"""
        return self._loaded and self.settings.FINBERT_ENABLED


def create_finbert_analyzer() -> FinBERTAnalyzer:
    """Factory function to create FinBERTAnalyzer"""
    return FinBERTAnalyzer()