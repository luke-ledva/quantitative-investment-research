import numpy as np
import pandas as pd
import pytest


def make_panel(n_months=600, n_assets=20, seed=0, persistence=0.0, drift_scale=0.0):
    """Synthetic monthly returns. With ``drift_scale>0`` each asset has a slowly
    varying expected return (AR(1) with coefficient ``persistence``), which plants
    genuine momentum; with ``drift_scale=0`` returns are i.i.d. noise."""
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1950-01", periods=n_months, freq="M")
    mu = np.zeros((n_months, n_assets))
    for t in range(1, n_months):
        mu[t] = persistence * mu[t - 1] + drift_scale * rng.standard_normal(n_assets)
    r = mu + 0.05 * rng.standard_normal((n_months, n_assets))
    return pd.DataFrame(r, index=idx, columns=[f"A{i}" for i in range(n_assets)])


@pytest.fixture
def noise_panel():
    return make_panel(seed=1)


@pytest.fixture
def momentum_panel():
    return make_panel(seed=2, persistence=0.98, drift_scale=0.002)
