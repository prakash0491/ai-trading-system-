"""TimesFM 2.5 adapter. Channel zero is the mean, channel five the median."""
import logging
import numpy as np

from app.config import get_settings
from app.forecasting.contract import checkpoint, decode

logger = logging.getLogger(__name__)


class TimesFMForecaster:
    def __init__(self, batch_size=1):
        self.batch_size = batch_size
        self.settings = get_settings()
        self.model = None

    def load_model(self):
        if self.is_available():
            return True
        try:
            from timesfm import TimesFM_2p5_200M_torch, ForecastConfig
            import torch
            directory = checkpoint(self.settings.TIMESFM_MODEL, self.settings.TIMESFM_REVISION)
            model = TimesFM_2p5_200M_torch(torch_compile=False)
            model.model.device = torch.device(self.settings.TIMESFM_DEVICE)
            model.model.device_count = 1
            model.load_checkpoint(directory)
            model.compile(ForecastConfig(max_context=self.settings.TIMESFM_CONTEXT_LENGTH,
                                         per_core_batch_size=self.batch_size,
                                         max_horizon=self.settings.TIMESFM_PREDICTION_LENGTH,
                                         use_continuous_quantile_head=True,
                                         fix_quantile_crossing=True))
            self.model = model
            return True
        except Exception as exc:
            logger.error("TimesFM load failed: %s", exc)
            return False

    def is_available(self):
        return self.model is not None

    def forecast(self, context, prediction_length=None):
        return self.forecast_batch([context], prediction_length)[0]

    def forecast_batch(self, contexts, prediction_length=None):
        results = [None] * len(contexts)
        if not contexts or not self.load_model():
            return results
        horizon = prediction_length or self.settings.TIMESFM_PREDICTION_LENGTH
        valid = []
        for index, context in enumerate(contexts):
            try:
                x = np.asarray(context, dtype=float)[-self.settings.TIMESFM_CONTEXT_LENGTH:]
            except (ValueError, TypeError, IndexError):
                continue
            if x.ndim == 1 and x.size and np.isfinite(x).all() and x.min() > 0:
                valid.append((index, x))
        if not valid:
            return results
        try:
            points, full = self.model.forecast(inputs=[x.copy() for _, x in valid], horizon=horizon)
            if full.shape != (len(valid), horizon, 10) or points.shape != (len(valid), horizon):
                raise ValueError("Unexpected TimesFM channel layout")
        except Exception as exc:
            logger.error("TimesFM forecast failed: %s", exc)
            return results
        for (index, x), point, channels in zip(valid, points, full, strict=True):
            if not np.isfinite(channels).all() or not np.allclose(point, channels[:, 5]):
                continue
            try:
                result = decode("timesfm-2.5", float(x[-1]), horizon,
                                channels[:, [1, 5, 9]], channels[:, 0])
            except ValueError:
                continue
            result["quantiles"] = {f"q{i*10}": channels[:, i].tolist() for i in range(1, 10)}
            results[index] = result
        return results


def create_timesfm_forecaster():
    return TimesFMForecaster()
