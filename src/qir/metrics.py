"""Performance metrics for monthly return series (decimal, excess of cash
where a Sharpe ratio is reported)."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 12


def annualized_mean(r: pd.Series) -> float:
    return float(r.mean() * PERIODS_PER_YEAR)


def annualized_vol(r: pd.Series) -> float:
    return float(r.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR))


def sharpe_ratio(excess: pd.Series) -> float:
    sd = excess.std(ddof=1)
    return float(excess.mean() / sd * np.sqrt(PERIODS_PER_YEAR)) if sd > 0 else np.nan


def sortino_ratio(excess: pd.Series) -> float:
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    return float(excess.mean() / downside * np.sqrt(PERIODS_PER_YEAR)) if downside > 0 else np.nan


def cagr(r: pd.Series) -> float:
    wealth = float((1.0 + r).prod())
    years = len(r) / PERIODS_PER_YEAR
    return wealth ** (1.0 / years) - 1.0 if wealth > 0 else -1.0


def drawdown(r: pd.Series) -> pd.Series:
    wealth = (1.0 + r).cumprod()
    peak = np.maximum(wealth.cummax(), 1.0)  # starting capital counts as a peak
    return wealth / peak - 1.0


def max_drawdown(r: pd.Series) -> float:
    return float(drawdown(r).min())


def summarize(r: pd.Series, turnover: Optional[pd.Series] = None) -> Dict[str, float]:
    r = r.dropna()
    out = {
        "start": str(r.index[0]), "end": str(r.index[-1]), "months": int(len(r)),
        "ann_mean": annualized_mean(r), "ann_vol": annualized_vol(r),
        "sharpe": sharpe_ratio(r), "sortino": sortino_ratio(r), "cagr": cagr(r),
        "max_drawdown": max_drawdown(r), "skew": float(r.skew()),
        "excess_kurtosis": float(r.kurt()), "hit_rate": float((r > 0).mean()),
        "worst_month": float(r.min()), "best_month": float(r.max()),
    }
    if turnover is not None:
        out["avg_monthly_turnover"] = float(turnover.reindex(r.index).mean())
    return out
