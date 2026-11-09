import numpy as np
import pandas as pd
import pytest

from qir import stats


def test_nw_lag0_equals_white_hc0():
    rng = np.random.default_rng(0)
    n = 400
    x = rng.standard_normal(n)
    y = 1.0 + 2.0 * x + rng.standard_normal(n) * (1 + np.abs(x))
    res = stats.ols_newey_west(pd.Series(y), pd.DataFrame({"x": x}), lags=0)
    X = np.column_stack([np.ones(n), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    XtXi = np.linalg.inv(X.T @ X)
    V = XtXi @ (X.T * u ** 2) @ X @ XtXi
    assert res.params.to_numpy() == pytest.approx(b)
    assert res.se.to_numpy() == pytest.approx(np.sqrt(np.diag(V)))


def test_nw_inflates_se_under_positive_autocorrelation():
    rng = np.random.default_rng(1)
    e = rng.standard_normal(3000)
    x = np.empty_like(e)
    x[0] = e[0]
    for t in range(1, len(e)):
        x[t] = 0.7 * x[t - 1] + e[t]
    s = pd.Series(x)
    assert stats.mean_test(s, lags=12).se["const"] > 1.8 * stats.mean_test(s, lags=0).se["const"]


def test_fama_macbeth_recovers_planted_slope():
    rng = np.random.default_rng(2)
    idx = pd.period_range("1960-01", periods=300, freq="M")
    sig = pd.DataFrame(rng.standard_normal((300, 30)), index=idx)
    z = stats.rank_standardize(sig)
    nxt = 0.01 * z + 0.05 * rng.standard_normal((300, 30))
    rets = nxt.shift(1)  # so that returns.shift(-1) == nxt
    slopes, res = stats.fama_macbeth(sig, rets)
    assert res.params["const"] == pytest.approx(0.01, abs=0.002)
    assert res.tstat["const"] > 10
    assert slopes.index[0] == idx[1]


def test_quantile_returns_monotone_with_planted_signal():
    rng = np.random.default_rng(3)
    idx = pd.period_range("1960-01", periods=240, freq="M")
    sig = pd.DataFrame(rng.standard_normal((240, 25)), index=idx)
    rets = (0.02 * sig + 0.01 * rng.standard_normal((240, 25))).shift(1)
    q = stats.quantile_returns(sig, rets, 5).mean()
    assert list(q.sort_values().index) == [1, 2, 3, 4, 5]


def test_bootstrap_mean_distribution():
    x = np.random.default_rng(4).normal(0.5, 1.0, 500)
    boot = stats.stationary_bootstrap(x, np.mean, n_boot=2000, mean_block=5, seed=1)
    assert boot.mean() == pytest.approx(x.mean(), abs=0.02)
    assert boot.std() == pytest.approx(1 / np.sqrt(500), rel=0.25)


def test_psr_and_dsr_properties():
    assert stats.probabilistic_sharpe_ratio(0.1, 0.1, 100, 0, 3) == pytest.approx(0.5)
    r = pd.Series(np.random.default_rng(5).normal(0.01, 0.04, 600))
    few = stats.deflated_sharpe_ratio(r, np.random.default_rng(6).normal(0, 0.05, 5))
    many = stats.deflated_sharpe_ratio(r, np.random.default_rng(6).normal(0, 0.05, 500))
    assert many < few  # more trials searched -> higher hurdle
