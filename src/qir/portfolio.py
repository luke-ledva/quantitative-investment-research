"""Turn signals into portfolio weights (indexed by formation month)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def cross_sectional_weights(
    signal: pd.DataFrame,
    quantile: float = 0.2,
    long_only: bool = False,
    min_assets: int = 5,
) -> pd.DataFrame:
    """Equal-weighted top-minus-bottom quantile portfolio.

    Each month, the ``k = max(1, floor(quantile * n))`` assets with the highest
    signal get weight ``+1/k`` and the ``k`` lowest get ``-1/k`` (dollar-neutral,
    gross exposure 2). With ``long_only`` only the top leg is held (weights sum
    to 1). Months with fewer than ``min_assets`` valid signals get zero weight.
    """
    if not 0 < quantile <= 0.5:
        raise ValueError("quantile must be in (0, 0.5]")
    n = signal.notna().sum(axis=1)
    k = np.maximum(1, np.floor(quantile * n + 1e-9)).astype(int)
    k = np.minimum(k, (n // 2).clip(lower=1))
    ranks = signal.rank(axis=1, method="first", ascending=True)
    top = ranks.gt(n - k, axis=0) & signal.notna()
    bottom = ranks.le(k, axis=0) & signal.notna()
    w = top.astype(float).div(k, axis=0)
    if not long_only:
        w = w - bottom.astype(float).div(k, axis=0)
    w[n < min_assets] = 0.0
    return w.fillna(0.0)


def overlapping_weights(weights: pd.DataFrame, holding: int) -> pd.DataFrame:
    """Jegadeesh-Titman overlapping portfolios: average of the last ``holding``
    formation-month weight vectors (each cohort held for ``holding`` months)."""
    if holding == 1:
        return weights
    return weights.rolling(window=holding, min_periods=holding).mean().fillna(0.0)


def tsmom_weights(
    direction: pd.DataFrame,
    volatility: pd.DataFrame,
    target_vol: float = 0.10,
    max_leverage: float = 3.0,
) -> pd.DataFrame:
    """Volatility-scaled time-series momentum (Moskowitz, Ooi & Pedersen 2012).

    Asset weight = direction * min(target_vol / sigma, max_leverage) / N_t, where
    N_t is the number of assets with both a direction and a volatility estimate.
    Pass ``direction`` = +1 everywhere to obtain the always-long control.
    """
    valid = direction.notna() & volatility.notna() & (volatility > 0)
    scale = (target_vol / volatility).clip(upper=max_leverage)
    n = valid.sum(axis=1).replace(0, np.nan)
    w = (direction * scale).where(valid).div(n, axis=0)
    return w.fillna(0.0)
