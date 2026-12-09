"""Performance metrics for backtest equity curves."""

from __future__ import annotations

import numpy as np


def sharpe_ratio(returns: np.ndarray, periods_per_year: float) -> float:
    """Annualised Sharpe ratio (risk-free rate assumed zero).

    Returns 0.0 for a flat or single-point series instead of dividing
    by a zero standard deviation.
    """
    returns = np.asarray(returns, dtype=float)
    if returns.size < 2:
        return 0.0
    std = returns.std(ddof=1)
    # Guard against floating-point noise: a constant series has a
    # mathematically zero std, but numpy can report ~1e-19 instead.
    if std <= 1e-12 * max(1.0, abs(returns.mean())):
        return 0.0
    return float(returns.mean() / std * np.sqrt(periods_per_year))


def max_drawdown(equity: np.ndarray) -> float:
    """Largest peak-to-trough fall in equity, as a positive fraction of
    the peak (0.0 if equity never falls)."""
    equity = np.asarray(equity, dtype=float)
    if equity.size == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(peak > 0, (peak - equity) / peak, 0.0)
    return float(dd.max())


def max_drawdown_abs(equity: np.ndarray) -> float:
    """Largest peak-to-trough fall in absolute currency units."""
    equity = np.asarray(equity, dtype=float)
    if equity.size == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    return float((peak - equity).max())


def total_return(equity: np.ndarray) -> float:
    """Final equity minus starting equity."""
    equity = np.asarray(equity, dtype=float)
    if equity.size == 0:
        return 0.0
    return float(equity[-1] - equity[0])
