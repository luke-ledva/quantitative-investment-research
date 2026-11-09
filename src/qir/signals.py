"""Momentum signal construction.

Timing convention (used throughout the package): a signal value labelled month
``t`` uses only returns realised in months ``<= t``. Portfolios formed from it
are held over month ``t+1``. The backtester enforces the one-month shift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def cumulative_return(returns: pd.DataFrame, lookback: int, skip: int = 0) -> pd.DataFrame:
    """Compounded return over months ``t-lookback+1 ... t-skip``.

    ``lookback=12, skip=1`` is the classic "12-1" momentum signal: the 11 months
    from t-11 to t-1, skipping the most recent month to avoid the well-known
    one-month reversal. A value is NaN unless every month in the window is
    observed.
    """
    if lookback <= skip or skip < 0:
        raise ValueError("require lookback > skip >= 0")
    window = lookback - skip
    log_r = np.log1p(returns)
    summed = log_r.rolling(window=window, min_periods=window).sum()
    return np.expm1(summed.shift(skip))


def momentum_signal(returns: pd.DataFrame, lookback: int = 12, skip: int = 1) -> pd.DataFrame:
    """Cross-sectional momentum score (past compounded return)."""
    return cumulative_return(returns, lookback, skip)


def ts_momentum_signal(excess_returns: pd.DataFrame, lookback: int = 12, skip: int = 0) -> pd.DataFrame:
    """Time-series momentum: sign (+1/-1) of the asset's own past excess return."""
    cum = cumulative_return(excess_returns, lookback, skip)
    return np.sign(cum).where(cum.notna())


def trailing_volatility(returns: pd.DataFrame, window: int = 36, min_periods: int = 24) -> pd.DataFrame:
    """Annualised trailing volatility using months ``<= t`` only."""
    return returns.rolling(window=window, min_periods=min_periods).std() * np.sqrt(12)
