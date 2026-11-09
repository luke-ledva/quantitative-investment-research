"""Vectorised monthly backtester with drift-adjusted turnover and costs.

Convention: ``weights`` row ``t`` is chosen at the close of month ``t`` using
information available then, and earns the asset returns of month ``t+1``.
All output series are indexed by the *realised* month ``t+1``.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class BacktestResult:
    gross: pd.Series      # portfolio return before costs, realised month index
    net: pd.Series        # after transaction costs
    turnover: pd.Series   # sum |trade| at the formation that opened this month
    costs: pd.Series
    weights: pd.DataFrame # formation-month weights actually used

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame({"gross": self.gross, "net": self.net,
                             "turnover": self.turnover, "cost": self.costs})


def run_backtest(weights: pd.DataFrame, returns: pd.DataFrame, cost_bps: float = 10.0) -> BacktestResult:
    """Simulate a monthly-rebalanced portfolio.

    Turnover at formation ``t`` is ``sum_i |w_t,i - w~_t,i|`` where ``w~`` are the
    previous weights after drifting with month-``t`` returns:
    ``w~_t,i = w_{t-1,i} (1 + r_t,i) / (1 + sum_j w_{t-1,j} r_t,j)``.
    The cost of trades made at formation ``t`` (``cost_bps`` per unit of notional
    traded, one-way) is charged to the return realised over month ``t+1``.
    """
    cols = weights.columns.intersection(returns.columns)
    w = weights[cols].reindex(returns.index).fillna(0.0)
    r = returns[cols].reindex(w.index)

    active = w.abs().sum(axis=1) > 0
    if not active.any():
        raise ValueError("weights are zero everywhere")
    w = w.loc[active.idxmax():]
    r = r.loc[w.index]

    r_filled = r.fillna(0.0)
    # Drifted previous weights at each formation date.
    w_prev = w.shift(1).fillna(0.0)
    port_prev = (w_prev * r_filled).sum(axis=1)
    drifted = (w_prev * (1.0 + r_filled)).div(1.0 + port_prev, axis=0)
    turnover = (w - drifted).abs().sum(axis=1)
    costs = turnover * cost_bps / 1e4

    # Realised next-month returns, labelled by the realised month.
    gross = (w * r_filled.shift(-1)).sum(axis=1).shift(1)
    turnover_lab = turnover.shift(1)
    costs_lab = costs.shift(1)
    out = pd.DataFrame({"gross": gross, "turnover": turnover_lab, "cost": costs_lab}).iloc[1:]
    out["net"] = out["gross"] - out["cost"]
    return BacktestResult(out["gross"], out["net"], out["turnover"], out["cost"], w)
