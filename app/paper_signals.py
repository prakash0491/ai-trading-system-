"""Aligned intraday features and cached paper signals for multiple instruments."""

from collections import deque
from dataclasses import asdict

import numpy as np
import pandas as pd

from app.config import Settings
from app.data.indicators import TechnicalIndicators
from app.forecasting.chronos_model import ChronosForecaster
from app.forecasting.contract import decode
from app.forecasting.timesfm_model import TimesFMForecaster
from app.market_feed import STEP
from app.strategy.signal_engine import SignalEngine

FRAMES = (5, 15, 30, 60)
MODES = ("TECHNICAL", "CHRONOS_ONLY", "TIMESFM_ONLY", "CHRONOS_TIMESFM", "CHRONOS_TIMESFM_TECHNICAL")
CAPITALS = (1000, 10000, 50000, 100000)


def horizon_forecast(value, prices, horizon):
    """Recompute direction and uncertainty from the requested one-hour endpoint."""
    if value is None:
        return None
    try:
        if value["last_price"] != prices[-1]:
            return None
        quantiles = {key: list(series[:horizon]) for key, series in value["quantiles"].items()}
        if not all(len(q) == horizon and np.isfinite(q).all() for q in quantiles.values()):
            return None
        levels = np.column_stack([quantiles[k] for k in ("q10", "q50", "q90")])
        result = decode(value["model"], float(prices[-1]), horizon, levels, value["mean"][:horizon])
        result["quantiles"] = quantiles
        return result
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        return None


def accounts(models):
    for minutes in FRAMES:
        for mode in MODES if models else MODES[:1]:
            for capital in CAPITALS:
                yield minutes, mode, capital


def combine(batch):
    return dict(
        open=batch[0]["open"],
        high=max(x["high"] for x in batch),
        low=min(x["low"] for x in batch),
        close=batch[-1]["close"],
        volume=sum(x["volume"] for x in batch),
    )


class Signals:
    def __init__(self, symbols, models=False):
        self.models = models
        self.unavailable = set()
        self.pending = {name: [] for name in symbols}
        self.series = {(name, n): deque(maxlen=512) for name in symbols for n in FRAMES}
        self.engines = {}
        self.indicators = TechnicalIndicators()
        for minutes in FRAMES:
            engine = SignalEngine()
            engine.settings = Settings(
                _env_file=None, PAPER_TRADING=True, ENVIRONMENT="paper", FORECAST_HORIZON=60 // minutes
            )
            self.engines[minutes] = engine
        if models:
            self.chronos = ChronosForecaster()
            self.timesfm = TimesFMForecaster(batch_size=len(symbols) * len(FRAMES))

    def append(self, stamp, symbol, row):
        batch = self.pending[symbol]
        if batch and batch[-1][0] + STEP != stamp:
            batch.clear()
        batch.append((stamp, row))
        del batch[:-12]
        offset = stamp.hour * 60 + stamp.minute - 555 + 5
        ready = []
        for minutes in FRAMES:
            count = minutes // 5
            if offset % minutes or len(batch) < count:
                continue
            window = batch[-count:]
            first = window[0][0]
            if first.date() != stamp.date():
                continue
            self.series[symbol, minutes].append((first, combine([x for _, x in window])))
            ready.append(minutes)
        return ready

    def latest(self, symbol, minutes):
        history = self.series[symbol, minutes]
        index, rows = zip(*history)
        frame = pd.DataFrame(rows, index=pd.DatetimeIndex(index))
        indicators = self.indicators.calculate_all(frame)
        return self.indicators.get_latest_indicators(indicators), frame.close.to_numpy()

    def evaluate_batch(self, ready):
        """Predict independent series in one batch per model, then select each horizon."""
        prepared = {}
        forecasts = {}
        for key in ready:
            if len(self.series[key]) >= 50:
                prepared[key] = self.latest(*key)
        keys = [key for key in prepared if len(self.series[key]) == 512]
        if self.models and keys:
            inputs = [prepared[key][1] for key in keys]
            longest = max(60 // minutes for _, minutes in keys)
            outputs = []
            for name, adapter in (("chronos", self.chronos), ("timesfm", self.timesfm)):
                if name in self.unavailable:
                    outputs.append([None] * len(keys))
                    continue
                try:
                    values = adapter.forecast_batch(inputs, longest)
                    if len(values) != len(keys):
                        raise ValueError("Incomplete forecast batch")
                except (RuntimeError, OSError, ValueError, TypeError):
                    values = [None] * len(keys)
                outputs.append(values)
            forecasts.update(zip(keys, zip(*outputs, strict=True), strict=True))
        return [self.evaluate(*key, prepared=prepared, forecasts=forecasts) for key in ready]

    def evaluate(self, symbol, minutes, *, prepared=None, forecasts=None):
        series = self.series[symbol, minutes]
        out = dict(symbol=symbol, minutes=minutes, context=len(series), signals={}, forecasts={})
        if len(series) < 50:
            return out
        tech, prices = (
            prepared[symbol, minutes] if prepared is not None else self.latest(symbol, minutes)
        )
        # Stops, targets and the holding clock always use five-minute execution bars.
        if minutes != 5:
            short = prepared.get((symbol, 5)) if prepared is not None else None
            tech["atr"] = (short or self.latest(symbol, 5))[0]["atr"]
            tech["volume"] = self.series[symbol, 5][-1][1]["volume"]
        engine = self.engines[minutes]
        c = t = None
        if self.models and len(series) == 512:
            if forecasts is None:
                c = self.chronos.forecast(prices, 60 // minutes)
                t = self.timesfm.forecast(prices, 60 // minutes)
            else:
                c, t = forecasts[symbol, minutes]
            c = horizon_forecast(c, prices, 60 // minutes)
            t = horizon_forecast(t, prices, 60 // minutes)
            for key, value in [("chronos", c), ("timesfm", t)]:
                if value is not None:
                    out["forecasts"][key] = dict(
                        median=value["median_final"],
                        last=float(prices[-1]),
                        lower=value["quantiles"]["q10"][-1],
                        upper=value["quantiles"]["q90"][-1],
                    )
                else:
                    out.setdefault("unavailable", []).append(key)
        for mode in MODES if self.models and len(series) == 512 else MODES[:1]:
            if any(key.upper() in mode for key in out.get("unavailable", [])):
                continue
            decision = engine.generate_signal(c, t, tech, mode=mode)
            if decision.invalid or not np.isfinite(tech["atr"]):
                out.setdefault("invalid", []).append(mode)
                continue
            decision.technical_indicators = {k: float(tech[k]) for k in ("atr", "volume")}
            out["signals"][mode] = asdict(decision)
        return out
