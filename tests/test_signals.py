import numpy as np
import pandas as pd
import pytest

from qir.signals import cumulative_return, momentum_signal, ts_momentum_signal, trailing_volatility


def test_12_1_matches_manual_product(noise_panel):
    r = noise_panel
    sig = momentum_signal(r, 12, 1)
    t = 40
    manual = np.prod(1 + r.iloc[t - 11 : t, 0].to_numpy()) - 1  # months t-11 .. t-1
    assert sig.iloc[t, 0] == pytest.approx(manual)
    assert sig.iloc[:11].isna().all().all()  # needs 11 months of history + skip
    assert sig.iloc[12].notna().all()


def test_no_lookahead(noise_panel):
    """Changing returns from month T onward must not change any signal before T."""
    r = noise_panel
    T = 200
    shocked = r.copy()
    shocked.iloc[T:] = shocked.iloc[T:] * -3 + 0.5
    for L, S in [(12, 1), (6, 0), (24, 12)]:
        a, b = cumulative_return(r, L, S), cumulative_return(shocked, L, S)
        pd.testing.assert_frame_equal(a.iloc[:T], b.iloc[:T])
    # with skip=1, the signal at T is also unaffected by month T's return
    pd.testing.assert_frame_equal(momentum_signal(r).iloc[: T + 1], momentum_signal(shocked).iloc[: T + 1])


def test_missing_data_propagates_nan(noise_panel):
    r = noise_panel.copy()
    r.iloc[50, 0] = np.nan
    sig = momentum_signal(r, 12, 1)
    assert sig.iloc[51:62, 0].isna().all()   # windows containing month 50
    assert sig.iloc[62, 0] == sig.iloc[62, 0]  # recovered


def test_invalid_window():
    with pytest.raises(ValueError):
        cumulative_return(pd.DataFrame({"a": [0.1] * 5}), 1, 1)


def test_tsmom_sign_and_vol(noise_panel):
    s = ts_momentum_signal(noise_panel, 12)
    assert set(np.unique(s.dropna().to_numpy())) <= {-1.0, 1.0}
    v = trailing_volatility(noise_panel)
    assert v.iloc[22].isna().all() and v.iloc[23].notna().all()
    assert v.iloc[-1].mean() == pytest.approx(0.05 * np.sqrt(12), rel=0.2)
