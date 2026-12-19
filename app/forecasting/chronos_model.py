"""One Chronos-2 decoding path for batch and single inference."""
import logging
from copy import deepcopy

import numpy as np
from app.config import get_settings
from app.forecasting.contract import checkpoint, decode

logger = logging.getLogger(__name__)


class ChronosForecaster:
    def __init__(self):
        self.settings = get_settings()
        self.pipeline = None
        self._cache = {}

    def load_model(self):
        if self.is_available():
            return True
        try:
            from chronos import Chronos2Pipeline
            import torch
            directory = checkpoint(self.settings.CHRONOS_MODEL, self.settings.CHRONOS_REVISION)
            self.pipeline = Chronos2Pipeline.from_pretrained(
                directory, device_map=self.settings.CHRONOS_DEVICE, dtype=torch.float32)
            return True
        except Exception as exc:
            logger.error("Chronos load failed: %s", exc)
            return False

    def is_available(self):
        return self.pipeline is not None

    def clear_cache(self):
        self._cache.clear()

    def forecast(self, context, prediction_length=None):
        return self.forecast_batch([context], prediction_length)[0]

    def forecast_batch(self, contexts, prediction_length=None):
        horizon = prediction_length or self.settings.CHRONOS_PREDICTION_LENGTH
        outputs = [None] * len(contexts)
        if not contexts or not self.load_model():
            return outputs
        pending = []
        for i, ctx in enumerate(contexts):
            x = np.asarray(ctx, dtype=float)[-self.settings.CHRONOS_CONTEXT_LENGTH:]
            if x.ndim != 1 or not x.size or not np.isfinite(x).all() or x.min() <= 0:
                continue
            key = (self.settings.CHRONOS_MODEL, self.settings.CHRONOS_REVISION, horizon, x.tobytes())
            if key in self._cache:
                outputs[i] = deepcopy(self._cache[key])
            else:
                pending.append((i, key, x))
        if not pending:
            return outputs
        try:
            quantiles, points = self.pipeline.predict_quantiles(
                inputs=[x.astype(np.float32) for _, _, x in pending],
                prediction_length=horizon, quantile_levels=[.1, .5, .9], cross_learning=False)
            for (i, key, x), q, point in zip(pending, quantiles, points, strict=True):
                values = q.cpu().numpy()
                if values.shape != (1, horizon, 3):
                    raise ValueError("Unexpected Chronos output")
                try:
                    result = decode("chronos-2", float(x[-1]), horizon, values[0], point.cpu().numpy()[0])
                except ValueError:
                    continue
                if len(self._cache) >= 2048:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[key] = deepcopy(result)
                outputs[i] = result
        except Exception as exc:
            logger.error("Chronos forecast failed: %s", exc)
        return outputs


def create_chronos_forecaster():
    return ChronosForecaster()
