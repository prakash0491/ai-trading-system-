"""Explicit, validated forecast contract shared by both price models."""
from pathlib import Path
import numpy as np


def checkpoint(name, revision):
    if Path(name).is_dir():
        return str(Path(name).resolve())
    local = Path(__file__).resolve().parents[2] / ".paper-models" / revision
    if local.is_dir() and (local/"model.safetensors").is_file():
        return str(local)
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=name, revision=revision, local_files_only=True,
                             allow_patterns=["config.json", "model.safetensors"])


def decode(model, last, horizon, values, point):
    """Columns must be q10, median and q90, for each step in time."""
    values = np.asarray(values, dtype=float)
    point = np.asarray(point, dtype=float)
    if values.shape != (horizon, 3) or point.shape != (horizon,) or horizon < 1:
        raise ValueError("Unexpected forecast dimensions")
    if (not np.isfinite(values).all() or not np.isfinite(point).all()
            or not np.isfinite(last) or last <= 0 or np.any(values <= 0)
            or np.any(np.diff(values, axis=1) < 0)):
        raise ValueError("Invalid quantiles")
    low, median, high = values.T
    width = (high-low)/2.56
    if width[-1] <= 0:
        raise ValueError("Missing terminal uncertainty")
    final = float(median[-1])
    move = final - last
    return dict(model=model, last_price=float(last), prediction_length=horizon,
                mean=point.tolist(), std=width.tolist(),
                quantiles=dict(q10=low.tolist(), q50=median.tolist(), q90=high.tolist()),
                direction="UP" if move > 0 else "DOWN" if move < 0 else "NEUTRAL",
                confidence_score=float(min(1, abs(move)/width[-1])),
                median_final=final, price_change_pct=float(100*move/last))
