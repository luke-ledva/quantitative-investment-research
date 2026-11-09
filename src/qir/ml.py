"""Walk-forward ridge regression combining several momentum horizons.

Question: does a linear combination of horizons, re-estimated with only past
data, beat the single canonical 12-1 signal out of sample?

Leakage controls:
* features are cross-sectional ranks at formation month t (same-month info only);
* the target is the next-month cross-sectionally demeaned return, so a training
  row with formation month s is only usable once month s+1 has been realised;
* at a refit at formation month T, training rows satisfy s <= T-1.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .signals import cumulative_return
from .stats import rank_standardize

FEATURES: Dict[str, Tuple[int, int]] = {
    "rev_1_0": (1, 0),      # last month (short-term reversal)
    "mom_3_1": (3, 1),
    "mom_6_1": (6, 1),
    "mom_12_1": (12, 1),
    "mom_24_12": (24, 12),  # long-term (reversal) horizon
}


def build_features(returns: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    return {k: rank_standardize(cumulative_return(returns, L, S)) for k, (L, S) in FEATURES.items()}


def build_target(returns: pd.DataFrame) -> pd.DataFrame:
    """Next-month return minus the cross-sectional mean, labelled by formation month."""
    nxt = returns.shift(-1)
    return nxt.sub(nxt.mean(axis=1), axis=0)


def stack(features: Dict[str, pd.DataFrame], target: pd.DataFrame = None) -> pd.DataFrame:
    cols = {k: v.stack(future_stack=True) for k, v in features.items()}
    if target is not None:
        cols["y"] = target.stack(future_stack=True)
    return pd.DataFrame(cols)


def walk_forward_scores(returns: pd.DataFrame, first_refit: pd.Period, refit_every: int = 12,
                        alpha: float = 1.0, min_train_months: int = 120):
    """Return (scores, coefficients). ``scores`` is indexed by formation month and
    is NaN before ``first_refit``; ``coefficients`` records each refit."""
    feats = build_features(returns)
    panel = stack(feats, build_target(returns)).dropna()
    xcols = list(FEATURES)
    form_months = panel.index.get_level_values(0)

    scores = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    coef_rows = []
    refits = returns.index[returns.index >= first_refit][::refit_every]
    for T in refits:
        train = panel[form_months <= T - 1]
        if train.index.get_level_values(0).nunique() < min_train_months:
            continue
        model = Ridge(alpha=alpha).fit(train[xcols].to_numpy(), train["y"].to_numpy())
        coef_rows.append({"refit": str(T), "train_last_formation": str(train.index.get_level_values(0).max()),
                          **dict(zip(xcols, model.coef_))})
        apply_months = returns.index[(returns.index >= T) & (returns.index < T + refit_every)]
        for m in apply_months:
            x = pd.DataFrame({k: feats[k].loc[m] for k in xcols}).dropna()
            if len(x):
                scores.loc[m, x.index] = model.predict(x[xcols].to_numpy())
    return scores, pd.DataFrame(coef_rows)
