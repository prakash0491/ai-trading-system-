"""TimesFM 2.5 adapter. Channel zero is the mean, channel five the median."""
import logging
import numpy as np

from app.config import get_settings
from app.forecasting.contract import checkpoint, decode

logger = logging.getLogger(__name__)


class TimesFMForecaster:
    def __init__(self):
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
        if not self.load_model():
            return None
        horizon = prediction_length or self.settings.TIMESFM_PREDICTION_LENGTH
        try:
            x = np.asarray(context, dtype=float)[-self.settings.TIMESFM_CONTEXT_LENGTH:]
            if x.ndim != 1 or not x.size or not np.isfinite(x).all() or x.min() <= 0:
                return None
            points, full = self.model.forecast(inputs=[x.copy()], horizon=horizon)
            if full.shape != (1, horizon, 10) or not np.allclose(points, full[:, :, 5]):
                raise ValueError("Unexpected TimesFM channel layout")
            result = decode("timesfm-2.5", float(x[-1]), horizon, full[0][:, [1, 5, 9]], full[0, :, 0])
            result["quantiles"] = {f"q{i*10}": full[0, :, i].tolist() for i in range(1, 10)}
            return result
        except Exception as exc:
            logger.error("TimesFM forecast failed: %s", exc)
            return None


def create_timesfm_forecaster():
    return TimesFMForecaster()
