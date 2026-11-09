import numpy as np
import pandas as pd
import pytest

from qir import metrics


def test_max_drawdown_known_path():
    r = pd.Series([0.10, -0.50, 0.20, 0.50])
    # wealth 1.1, 0.55, 0.66, 0.99 ; peak 1.1 -> trough 0.55 = -50%
    assert metrics.max_drawdown(r) == pytest.approx(-0.5)
    assert metrics.max_drawdown(pd.Series([-0.1, 0.05])) == pytest.approx(-0.1)


def test_sharpe_and_vol():
    r = pd.Series([0.01, 0.03] * 60)
    assert metrics.annualized_mean(r) == pytest.approx(0.24)
    sd = r.std(ddof=1)
    assert metrics.sharpe_ratio(r) == pytest.approx(0.02 / sd * np.sqrt(12))
    assert metrics.annualized_vol(r) == pytest.approx(sd * np.sqrt(12))


def test_cagr():
    r = pd.Series([0.01] * 24)
    assert metrics.cagr(r) == pytest.approx(1.01 ** 12 - 1)


def test_summary_keys():
    s = metrics.summarize(pd.Series([0.01, -0.02, 0.03], index=pd.period_range("2000-01", periods=3, freq="M")))
    assert s["months"] == 3 and s["start"] == "2000-01" and s["hit_rate"] == pytest.approx(2 / 3)
