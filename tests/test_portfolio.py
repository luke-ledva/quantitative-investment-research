import numpy as np
import pandas as pd
import pytest

from qir.portfolio import cross_sectional_weights, overlapping_weights, tsmom_weights


def test_long_short_selects_extremes():
    sig = pd.DataFrame([[5, 1, 3, 2, 4, np.nan, 0, 6, 7, 8]], columns=list("abcdefghij"), dtype=float)
    w = cross_sectional_weights(sig, quantile=0.2)  # n=9 valid -> k=1
    assert w.loc[0, "j"] == 1.0 and w.loc[0, "g"] == -1.0
    assert w.loc[0, "f"] == 0.0
    assert w.sum(axis=1).iloc[0] == pytest.approx(0.0)
    assert w.abs().sum(axis=1).iloc[0] == pytest.approx(2.0)


def test_quantile_sizes_and_long_only(noise_panel):
    sig = noise_panel  # any numbers work as a signal
    w = cross_sectional_weights(sig, 0.3)
    assert ((w > 0).sum(axis=1) == 6).all() and ((w < 0).sum(axis=1) == 6).all()
    wl = cross_sectional_weights(sig, 0.3, long_only=True)
    assert np.allclose(wl.sum(axis=1), 1.0) and (wl >= 0).all().all()
    w5 = cross_sectional_weights(sig, 0.5)
    assert ((w5 != 0).sum(axis=1) == 20).all()


def test_too_few_assets_gives_zero():
    sig = pd.DataFrame([[1.0, 2.0, np.nan, np.nan]])
    assert (cross_sectional_weights(sig, 0.5, min_assets=3) == 0).all().all()


def test_overlapping_average():
    w = pd.DataFrame({"a": [1.0, 0.0, 0.0], "b": [0.0, 1.0, 1.0]})
    o = overlapping_weights(w, 2)
    assert o.iloc[0].sum() == 0  # incomplete window -> flat
    assert o.iloc[1].tolist() == [0.5, 0.5] and o.iloc[2].tolist() == [0.0, 1.0]


def test_tsmom_scaling():
    d = pd.DataFrame({"a": [1.0], "b": [-1.0], "c": [np.nan]})
    v = pd.DataFrame({"a": [0.20], "b": [0.05], "c": [0.1]})
    w = tsmom_weights(d, v, target_vol=0.10, max_leverage=1.5)
    assert w.loc[0, "a"] == pytest.approx(0.5 / 2)
    assert w.loc[0, "b"] == pytest.approx(-1.5 / 2)  # capped leverage
    assert w.loc[0, "c"] == 0.0
