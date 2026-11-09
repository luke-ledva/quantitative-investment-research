"""Statistical inference: HAC regressions, Fama-MacBeth, bootstrap, and
multiple-testing-adjusted Sharpe ratios. Implemented directly in NumPy/SciPy so
every formula is visible and testable."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps

EULER_GAMMA = 0.5772156649015329


def default_nw_lags(n: int) -> int:
    """Newey-West (1994) plug-in rule: floor(4 (T/100)^(2/9))."""
    return int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))


@dataclass
class RegressionResult:
    params: pd.Series
    se: pd.Series
    tstat: pd.Series
    pvalue: pd.Series
    nobs: int
    lags: int
    r2: float


def ols_newey_west(y: pd.Series, X: Optional[pd.DataFrame] = None, lags: Optional[int] = None,
                   add_const: bool = True) -> RegressionResult:
    """OLS with Newey-West (Bartlett kernel) HAC standard errors.

    ``lags=0`` gives White (HC0) heteroskedasticity-robust errors. p-values use
    a Student-t with T-k degrees of freedom (slightly conservative).
    """
    data = pd.DataFrame({"__y": y})
    if X is not None:
        data = data.join(X if isinstance(X, pd.DataFrame) else X.to_frame(), how="inner")
    data = data.dropna()
    yv = data.pop("__y").to_numpy(float)
    if add_const:
        data.insert(0, "const", 1.0)
    names = list(data.columns)
    Xv = data.to_numpy(float)
    n, k = Xv.shape
    L = default_nw_lags(n) if lags is None else int(lags)

    XtX_inv = np.linalg.inv(Xv.T @ Xv)
    beta = XtX_inv @ Xv.T @ yv
    u = yv - Xv @ beta
    Xu = Xv * u[:, None]
    S = Xu.T @ Xu
    for lag in range(1, L + 1):
        weight = 1.0 - lag / (L + 1.0)
        G = Xu[lag:].T @ Xu[:-lag]
        S += weight * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(V))
    t = beta / se
    p = 2 * sps.t.sf(np.abs(t), df=n - k)
    ss_tot = np.sum((yv - yv.mean()) ** 2)
    r2 = 1 - np.sum(u ** 2) / ss_tot if ss_tot > 0 else np.nan
    mk = lambda a: pd.Series(a, index=names)
    return RegressionResult(mk(beta), mk(se), mk(t), mk(p), n, L, float(r2))


def mean_test(x: pd.Series, lags: Optional[int] = None) -> RegressionResult:
    """HAC t-test of H0: E[x] = 0."""
    return ols_newey_west(x, None, lags=lags)


def rank_standardize(signal: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional ranks scaled to mean 0, std 1 within each month (uses only
    same-month information, so no leakage across time)."""
    ranks = signal.rank(axis=1)
    z = ranks.sub(ranks.mean(axis=1), axis=0)
    return z.div(z.std(axis=1, ddof=0), axis=0)


def fama_macbeth(signal: pd.DataFrame, returns: pd.DataFrame, lags: Optional[int] = None,
                 min_assets: int = 5):
    """Monthly cross-sectional regressions of r_{i,t+1} on standardised signal_{i,t}.

    Returns ``(slopes, result)`` where ``slopes`` is indexed by realised month and
    ``result`` is a HAC test that the average slope is zero. The slope is the
    next-month return spread per one cross-sectional SD of signal rank.
    """
    z = rank_standardize(signal)
    nxt = returns.shift(-1)
    slopes = {}
    for t in z.index[:-1]:
        zi, ri = z.loc[t], nxt.loc[t]
        ok = zi.notna() & ri.notna()
        if ok.sum() < min_assets:
            continue
        x, y = zi[ok].to_numpy(), ri[ok].to_numpy()
        xc = x - x.mean()
        slopes[t + 1] = float(xc @ (y - y.mean()) / (xc @ xc))
    s = pd.Series(slopes, name="fm_slope").sort_index()
    return s, mean_test(s, lags=lags)


def quantile_returns(signal: pd.DataFrame, returns: pd.DataFrame, n_groups: int = 5,
                     min_assets: int = 10) -> pd.DataFrame:
    """Equal-weighted next-month return of each signal quantile (1 = lowest).
    Indexed by realised month."""
    nxt = returns.shift(-1)
    out = {}
    for t in signal.index[:-1]:
        s, r = signal.loc[t], nxt.loc[t]
        ok = s.notna() & r.notna()
        if ok.sum() < min_assets:
            continue
        groups = pd.qcut(s[ok].rank(method="first"), n_groups, labels=range(1, n_groups + 1))
        out[t + 1] = r[ok].groupby(groups, observed=False).mean()
    return pd.DataFrame(out).T.sort_index()


def stationary_bootstrap(x: np.ndarray, stat: Callable[[np.ndarray], float], n_boot: int = 5000,
                         mean_block: float = 6.0, seed: int = 0) -> np.ndarray:
    """Politis & Romano (1994) stationary bootstrap of a statistic, preserving
    short-range serial dependence via geometric block lengths."""
    x = np.asarray(x, float)
    n = len(x)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    pos = np.arange(n)
    chunk = 500
    for lo in range(0, n_boot, chunk):
        m = min(chunk, n_boot - lo)
        new_block = rng.random((m, n)) < 1.0 / mean_block
        new_block[:, 0] = True
        # index of the most recent block start for each position
        start_pos = np.where(new_block, pos, 0)
        start_pos = np.maximum.accumulate(start_pos, axis=1)
        start_val = rng.integers(n, size=(m, n))
        block_start = np.take_along_axis(start_val, start_pos, axis=1)
        idx = (block_start + pos - start_pos) % n
        for b in range(m):
            out[lo + b] = stat(x[idx[b]])
    return out


def probabilistic_sharpe_ratio(sr: float, sr_benchmark: float, n: int, skew: float,
                               kurtosis: float) -> float:
    """Bailey & Lopez de Prado (2012). ``sr`` and ``sr_benchmark`` are per-period
    (not annualised); ``kurtosis`` is raw (normal = 3)."""
    denom = np.sqrt(1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr ** 2)
    return float(sps.norm.cdf((sr - sr_benchmark) * np.sqrt(n - 1) / denom))


def expected_max_sharpe(trial_srs: Sequence[float]) -> float:
    """Expected maximum per-period Sharpe among N independent trials with zero
    true Sharpe and the observed cross-trial variance (False Strategy Theorem)."""
    srs = np.asarray(trial_srs, float)
    N = len(srs)
    sd = srs.std(ddof=1)
    return float(sd * ((1 - EULER_GAMMA) * sps.norm.ppf(1 - 1.0 / N)
                       + EULER_GAMMA * sps.norm.ppf(1 - 1.0 / (N * np.e))))


def deflated_sharpe_ratio(returns: pd.Series, trial_srs: Sequence[float]) -> float:
    """Bailey & Lopez de Prado (2014): probability that the true Sharpe exceeds
    the best Sharpe expected from pure luck across the trials searched. Treating
    correlated trials as independent overstates N, so this is conservative."""
    r = returns.dropna()
    sr = r.mean() / r.std(ddof=1)
    return probabilistic_sharpe_ratio(sr, expected_max_sharpe(trial_srs), len(r),
                                      float(r.skew()), float(r.kurt()) + 3.0)
