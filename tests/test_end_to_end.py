"""Sanity checks of the full pipeline on synthetic data with known truth."""
import numpy as np

from qir import ml, stats
from qir.research import Config, csmom, walk_forward_selection, run_grid, grid_configs
from qir.signals import momentum_signal
from conftest import make_panel


def test_detects_planted_momentum(momentum_panel):
    res = csmom(momentum_panel, Config(cost_bps=0))
    t = stats.mean_test(res.net).tstat["const"]
    assert t > 3


def test_no_false_discovery_on_noise():
    tstats = []
    for seed in range(10):
        r = make_panel(seed=100 + seed)
        tstats.append(stats.mean_test(csmom(r, Config(cost_bps=0)).net).tstat["const"])
    # under the null, |t| > 3 should essentially never happen
    assert max(abs(t) for t in tstats) < 3


def test_walk_forward_runs_and_is_causal(noise_panel):
    cfgs = grid_configs({"lookback": [6, 12], "skip": [1], "quantile": [0.2], "holding": [1]})
    net, _ = run_grid(noise_panel, cfgs)
    wf, picks = walk_forward_selection(net, min_train=120, test_size=60)
    assert len(picks) >= 5
    for _, p in picks.iterrows():
        assert p["train_end"] < p["test_start"]
    assert wf.index.is_monotonic_increasing and not wf.index.duplicated().any()


def test_ml_training_never_sees_the_future(momentum_panel):
    first = momentum_panel.index[300]
    scores, coefs = ml.walk_forward_scores(momentum_panel, first_refit=first, refit_every=24)
    assert len(coefs) > 0
    for _, row in coefs.iterrows():
        assert row["train_last_formation"] < row["refit"]
    assert scores.loc[: first - 1].isna().all().all()
    # momentum is planted, so the 12-1 coefficient should be positive on average
    assert coefs["mom_12_1"].mean() > 0
