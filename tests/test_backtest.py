import numpy as np
import pandas as pd
import pytest

from qir.backtest import run_backtest

IDX = pd.period_range("2000-01", periods=4, freq="M")


def test_weights_earn_next_month_return():
    r = pd.DataFrame({"a": [0.10, 0.20, -0.10, 0.05], "b": [0.0, -0.05, 0.03, 0.01]}, index=IDX)
    w = pd.DataFrame({"a": [1.0, 1.0, 0.0, 0.0], "b": [0.0, 0.0, 1.0, 1.0]}, index=IDX)
    res = run_backtest(w, r, cost_bps=0)
    # formed Jan -> earns Feb return of a; formed Feb -> Mar return of a; formed Mar -> Apr of b
    assert res.gross.index.tolist() == list(IDX[1:])
    assert res.gross.tolist() == pytest.approx([0.20, -0.10, 0.01])


def test_turnover_with_drift_and_costs():
    r = pd.DataFrame({"a": [0.0, 0.10, 0.0], "b": [0.0, -0.10, 0.0]}, index=IDX[:3])
    w = pd.DataFrame({"a": [0.5, 0.5, 0.5], "b": [0.5, 0.5, 0.5]}, index=IDX[:3])
    res = run_backtest(w, r, cost_bps=100)
    # initial build: turnover 1.0 charged to Feb. After Feb, drifted weights are
    # 0.55/0.45 (portfolio return 0), so rebalancing to 50/50 trades 0.10.
    assert res.turnover.tolist() == pytest.approx([1.0, 0.10])
    assert res.costs.tolist() == pytest.approx([0.01, 0.001])
    assert res.net.tolist() == pytest.approx([0.0 - 0.01, 0.0 - 0.001])


def test_buy_and_hold_has_no_rebalancing_turnover():
    r = pd.DataFrame({"a": [0.0, 0.10, 0.05, 0.0]}, index=IDX)
    w = pd.DataFrame({"a": [1.0] * 4}, index=IDX)
    res = run_backtest(w, r, cost_bps=10)
    assert res.turnover.tolist() == pytest.approx([1.0, 0.0, 0.0])


def test_future_returns_do_not_affect_past_pnl(noise_panel):
    from qir.portfolio import cross_sectional_weights
    from qir.signals import momentum_signal

    r = noise_panel
    T = 300
    shocked = r.copy()
    shocked.iloc[T:] = np.random.default_rng(9).normal(0, 0.2, shocked.iloc[T:].shape)
    a = run_backtest(cross_sectional_weights(momentum_signal(r)), r)
    b = run_backtest(cross_sectional_weights(momentum_signal(shocked)), shocked)
    # P&L realised before month T is identical
    pd.testing.assert_series_equal(a.net.loc[: r.index[T - 1]], b.net.loc[: r.index[T - 1]])
