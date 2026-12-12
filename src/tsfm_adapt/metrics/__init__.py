"""Forecast metrics, aggregated the GIFT-Eval way.

* MASE: per-window mean |y - median| divided by the in-sample seasonal-naive MAE of
  the window's full history (gluonts ``calculate_seasonal_error``; falls back to lag 1
  when the history is shorter than the season). Averaged over windows.
* WQL: sum over windows/steps/quantiles of the pinball loss, divided by the sum of |y|
  (gluonts ``MeanWeightedSumQuantileLoss``), at levels 0.1..0.9.
* PCE: probabilistic calibration error, mean over levels q of |coverage(q) - q|, with
  coverage(q) = fraction of target points below the q-quantile forecast.

* IW80: mean width of the 80% central interval (q0.9 - q0.1), per window divided by the same
  seasonal-naive scale as MASE (scale-free); ``iw80_rel`` divides by mean |y| instead.
  COV80: fraction of target points inside [q0.1, q0.9].

Quantile forecasts are [N, H, Q] over ``levels``; levels needed by a metric are
linearly interpolated from the model's own grid.
"""

from __future__ import annotations

import numpy as np

EVAL_LEVELS = np.round(np.arange(0.1, 1.0, 0.1), 2)


def interpolate_levels(q: np.ndarray, levels: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Interpolate quantile forecasts q[..., len(levels)] to target levels."""
    levels = np.asarray(levels, dtype=np.float64)
    idx = np.clip(np.searchsorted(levels, target), 1, len(levels) - 1)
    lo, hi = levels[idx - 1], levels[idx]
    w = np.clip((target - lo) / (hi - lo), 0.0, 1.0)
    return q[..., idx - 1] * (1 - w) + q[..., idx] * w


def seasonal_error(history: np.ndarray, season: int) -> float:
    h = history[~np.isnan(history)]
    m = season if len(h) > season else 1
    if len(h) <= m:
        return np.nan
    return float(np.mean(np.abs(h[m:] - h[:-m])))


def mase(y: np.ndarray, median: np.ndarray, scales: np.ndarray) -> float:
    err = np.nanmean(np.abs(y - median), axis=1) / scales
    return float(np.nanmean(err[np.isfinite(err)]))


def wql(y: np.ndarray, q: np.ndarray, levels: np.ndarray) -> float:
    q = interpolate_levels(q, levels, EVAL_LEVELS)
    diff = y[..., None] - q
    loss = 2 * np.maximum(EVAL_LEVELS * diff, (EVAL_LEVELS - 1) * diff)
    mask = ~np.isnan(y)
    return float(np.nansum(loss.mean(-1)[mask]) / np.nansum(np.abs(y[mask])))


def pce(y: np.ndarray, q: np.ndarray, levels: np.ndarray) -> float:
    q = interpolate_levels(q, levels, EVAL_LEVELS)
    mask = ~np.isnan(y)
    cover = (y[..., None] <= q)[mask].mean(0)
    return float(np.mean(np.abs(cover - EVAL_LEVELS)))


def evaluate(
    y: np.ndarray,
    q: np.ndarray,
    levels: np.ndarray,
    histories: list[np.ndarray],
    season: int,
) -> dict[str, float]:
    """All metrics for targets y[N, H] and quantile forecasts q[N, H, Q]."""
    levels = np.asarray(levels)
    median = interpolate_levels(q, levels, np.array([0.5]))[..., 0]
    scales = np.array([seasonal_error(h, season) for h in histories])
    lo, hi = interpolate_levels(q, levels, np.array([0.1, 0.9])).transpose(2, 0, 1)
    width = np.nanmean(np.where(np.isnan(y), np.nan, hi - lo), axis=1)
    ok = np.isfinite(width / scales)
    mask = ~np.isnan(y)
    return {
        "mase": mase(y, median, scales),
        "wql": wql(y, q, levels),
        "pce": pce(y, q, levels),
        "iw80": float(np.mean((width / scales)[ok])),
        "iw80_rel": float(np.nansum(np.where(mask, hi - lo, 0.0)) / np.nansum(np.abs(y[mask]))),
        "cov80": float(((y >= lo) & (y <= hi))[mask].mean()),
    }
