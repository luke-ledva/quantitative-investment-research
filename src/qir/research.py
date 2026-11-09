"""Experiment definitions. Everything here composes the causal building blocks
(signals -> weights -> backtest) so that sample splits are applied to realised
returns only after the strategy is computed with past data."""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, replace
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from . import metrics, stats
from .backtest import BacktestResult, run_backtest
from .portfolio import cross_sectional_weights, overlapping_weights, tsmom_weights
from .signals import momentum_signal, trailing_volatility, ts_momentum_signal

IS_END = pd.Period("1989-12", "M")
OOS_START = pd.Period("1990-01", "M")


@dataclass(frozen=True)
class Config:
    """Canonical specification, fixed before any results were inspected."""
    lookback: int = 12
    skip: int = 1
    quantile: float = 0.2
    holding: int = 1
    cost_bps: float = 10.0

    @property
    def label(self) -> str:
        return f"L{self.lookback}-S{self.skip}-q{self.quantile:g}-K{self.holding}"


GRID: Dict[str, List] = {
    "lookback": [3, 6, 9, 12, 18, 24],
    "skip": [0, 1],
    "quantile": [0.1, 0.2, 0.3, 0.5],
    "holding": [1, 3, 6],
}


def grid_configs(grid: Dict[str, List] = GRID, cost_bps: float = 10.0) -> List[Config]:
    keys = list(grid)
    return [Config(**dict(zip(keys, vals)), cost_bps=cost_bps) for vals in itertools.product(*grid.values())]


def in_sample(x):
    return x.loc[:IS_END]


def out_of_sample(x):
    return x.loc[OOS_START:]


def csmom(returns: pd.DataFrame, cfg: Config = Config(), long_only: bool = False) -> BacktestResult:
    sig = momentum_signal(returns, cfg.lookback, cfg.skip)
    w = cross_sectional_weights(sig, cfg.quantile, long_only=long_only)
    w = overlapping_weights(w, cfg.holding)
    return run_backtest(w, returns, cost_bps=cfg.cost_bps)


def equal_weight_benchmark(returns: pd.DataFrame) -> BacktestResult:
    w = returns.notna().astype(float)
    w = w.div(w.sum(axis=1), axis=0).fillna(0.0)
    return run_backtest(w, returns, cost_bps=0.0)


def run_grid(returns: pd.DataFrame, configs: Iterable[Config]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Net returns and turnover for each config (columns = config labels)."""
    net, turn = {}, {}
    for cfg in configs:
        res = csmom(returns, cfg)
        net[cfg.label], turn[cfg.label] = res.net, res.turnover
    return pd.DataFrame(net), pd.DataFrame(turn)


def grid_table(grid_net: pd.DataFrame, configs: List[Config]) -> pd.DataFrame:
    rows = []
    for cfg in configs:
        r_is, r_oos = in_sample(grid_net[cfg.label]).dropna(), out_of_sample(grid_net[cfg.label]).dropna()
        rows.append({**asdict(cfg), "label": cfg.label,
                     "is_sharpe": metrics.sharpe_ratio(r_is), "is_mean": metrics.annualized_mean(r_is),
                     "oos_sharpe": metrics.sharpe_ratio(r_oos), "oos_mean": metrics.annualized_mean(r_oos)})
    return pd.DataFrame(rows)


def walk_forward_selection(grid_net: pd.DataFrame, min_train: int = 240,
                           test_size: int = 60) -> Tuple[pd.Series, pd.DataFrame]:
    """Expanding-window parameter selection with sklearn's TimeSeriesSplit.

    In each fold, choose the config with the highest Sharpe over the training
    window, then record that config's returns over the following test window.
    Only realised (causal) strategy returns enter the selection.
    """
    data = grid_net.dropna(how="any")
    n_splits = (len(data) - min_train) // test_size
    tss = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
    pieces, picks = [], []
    for train_idx, test_idx in tss.split(data):
        if len(train_idx) < min_train:
            continue
        train, test = data.iloc[train_idx], data.iloc[test_idx]
        sr = train.mean() / train.std(ddof=1)
        best = sr.idxmax()
        pieces.append(test[best])
        picks.append({"train_end": str(train.index[-1]), "test_start": str(test.index[0]),
                      "test_end": str(test.index[-1]), "chosen": best,
                      "train_sharpe_ann": float(sr.max() * np.sqrt(12))})
    return pd.concat(pieces).rename("walk_forward"), pd.DataFrame(picks)


def factor_regressions(r: pd.Series, factors: pd.DataFrame) -> pd.DataFrame:
    """Monthly alpha (annualised) and loadings vs CAPM, FF3 and FF3+UMD, HAC errors."""
    specs = {"CAPM": ["Mkt-RF"], "FF3": ["Mkt-RF", "SMB", "HML"], "FF3+UMD": ["Mkt-RF", "SMB", "HML", "UMD"]}
    rows = []
    for name, cols in specs.items():
        res = stats.ols_newey_west(r, factors[cols])
        row = {"model": name, "alpha_ann": res.params["const"] * 12, "alpha_t": res.tstat["const"],
               "alpha_p": res.pvalue["const"], "r2": res.r2, "nobs": res.nobs}
        for c in cols:
            row[f"beta_{c}"] = res.params[c]
            row[f"t_{c}"] = res.tstat[c]
        rows.append(row)
    return pd.DataFrame(rows)


def tsmom(returns: pd.DataFrame, rf: pd.Series, lookback: int = 12, cost_bps: float = 10.0,
          target_vol: float = 0.10) -> Dict[str, BacktestResult]:
    """Time-series momentum on each industry vs an always-long control with the
    identical volatility scaling, isolating the value of the timing signal.
    Returns are excess of cash (each position is funded at the T-bill rate)."""
    excess = returns.sub(rf.reindex(returns.index), axis=0)
    direction = ts_momentum_signal(excess, lookback, skip=0)
    vol = trailing_volatility(excess)
    w_ts = tsmom_weights(direction, vol, target_vol)
    w_long = tsmom_weights(direction.abs(), vol, target_vol)
    return {"tsmom": run_backtest(w_ts, excess, cost_bps),
            "always_long": run_backtest(w_long, excess, cost_bps)}


def pooled_ts_predictability(returns: pd.DataFrame, rf: pd.Series, lookback: int = 12) -> stats.RegressionResult:
    """Pooled test of H4: next-month vol-normalised excess return on the sign of
    the trailing 12-month excess return, averaged across industries each month
    (one observation per month, so HAC errors handle serial correlation)."""
    excess = returns.sub(rf.reindex(returns.index), axis=0)
    direction = ts_momentum_signal(excess, lookback)
    vol = trailing_volatility(excess) / np.sqrt(12)
    nxt = (excess.shift(-1) / vol)
    prod = (direction * nxt).mean(axis=1).shift(1).dropna()
    return stats.mean_test(prod.rename("signed_next_return"))


def subperiod_table(r: pd.Series, bounds: List[Tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for lo, hi in bounds:
        x = r.loc[lo:hi].dropna()
        t = stats.mean_test(x)
        rows.append({"period": f"{lo} to {hi}", "months": len(x), "ann_mean": metrics.annualized_mean(x),
                     "ann_vol": metrics.annualized_vol(x), "sharpe": metrics.sharpe_ratio(x),
                     "t_mean": t.tstat["const"], "max_drawdown": metrics.max_drawdown(x)})
    return pd.DataFrame(rows)


def cost_sensitivity(returns: pd.DataFrame, cfg: Config, costs_bps: List[float]) -> pd.DataFrame:
    rows = []
    for c in costs_bps:
        res = csmom(returns, replace(cfg, cost_bps=c))
        for name, sl in [("full", slice(None)), ("in_sample", slice(None, IS_END)), ("out_of_sample", slice(OOS_START, None))]:
            x = res.net.loc[sl].dropna()
            rows.append({"cost_bps": c, "sample": name, "ann_mean": metrics.annualized_mean(x),
                         "sharpe": metrics.sharpe_ratio(x)})
    return pd.DataFrame(rows)


def breakeven_cost_bps(res: BacktestResult) -> float:
    """One-way cost (bps) at which the mean net return is zero."""
    return float(res.gross.mean() / res.turnover.mean() * 1e4)


def bear_market_conditioning(r: pd.Series, factors: pd.DataFrame, window: int = 24) -> stats.RegressionResult:
    """Daniel & Moskowitz (2016)-style test: is momentum weaker after market
    declines? Bear indicator = trailing ``window``-month cumulative market return
    < 0, measured at formation (known before the holding month)."""
    mkt = factors["Mkt-RF"] + factors["RF"]
    cum = np.expm1(np.log1p(mkt).rolling(window).sum())
    bear = (cum < 0).astype(float).where(cum.notna()).shift(1).rename("bear")
    return stats.ols_newey_west(r, bear.to_frame())
