import numpy as np
import pandas as pd


def mdape(y_true, y_pred) -> float:
    """Median absolute percentage error, in percent."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.median(np.abs(y_pred - y_true) / y_true) * 100)


def share_within(y_true, y_pred, limit: float = 0.10) -> float:
    """Percent of predictions within +/- limit of the true price."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float((np.abs(y_pred - y_true) / y_true <= limit).mean() * 100)


def rmse_log(y_true, y_pred) -> float:
    """RMSE on log(1 + price). Close to a typical percentage error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def segment_labels(y_true) -> np.ndarray:
    """Low = bottom 25%, Mid = 25th to 90th percentile, High = top 10% of prices."""
    y_true = np.asarray(y_true, dtype=float)
    low_cut = np.quantile(y_true, 0.25)
    high_cut = np.quantile(y_true, 0.90)
    return np.where(y_true < low_cut, "Low", np.where(y_true >= high_cut, "High", "Mid"))


def report(y_true, y_pred) -> pd.Series:
    """Main metrics from our business document, overall and per price segment."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    segments = segment_labels(y_true)

    result = {
        "MdAPE": mdape(y_true, y_pred),
        "Within10%": share_within(y_true, y_pred),
        "RMSE_log": rmse_log(y_true, y_pred),
    }
    for name in ["Low", "Mid", "High"]:
        mask = segments == name
        result[f"MdAPE_{name}"] = mdape(y_true[mask], y_pred[mask])
    return pd.Series(result)