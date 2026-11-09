#!/usr/bin/env python
"""Run the full research pipeline: download data, run every experiment, write
tables (results/), figures (reports/figures/) and reports/RESULTS.md.

Usage:  python scripts/run_all.py [--refresh] [--n-boot 5000]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from qir import data, metrics, ml, plots, research, stats
from qir.backtest import run_backtest
from qir.portfolio import cross_sectional_weights
from qir.report import md_table
from qir.research import IS_END, OOS_START, Config, in_sample, out_of_sample
from qir.signals import momentum_signal

ROOT = Path(__file__).resolve().parents[1]
RAW, RES, FIG = ROOT / "data" / "raw", ROOT / "results", ROOT / "reports" / "figures"
PCT = {k: "pct" for k in ["ann_mean", "ann_vol", "cagr", "max_drawdown", "alpha_ann", "worst_month",
                          "best_month", "hit_rate", "avg_monthly_turnover", "slope_monthly", "mean_monthly"]}


def samples(s: pd.Series):
    return {"full": s.dropna(), "in_sample": in_sample(s).dropna(), "out_of_sample": out_of_sample(s).dropna()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download data even if cached")
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args(argv)
    t0 = time.time()
    for d in (RES, FIG):
        d.mkdir(parents=True, exist_ok=True)

    data.ensure_all(RAW, force=args.refresh)
    manifest = json.loads((ROOT / "data" / "MANIFEST.json").read_text())
    F = data.load_factors(RAW)
    R = data.load_industries(30, "vw", RAW).loc[: F.index[-1]]
    rf = F["RF"]
    out = {"data": {"industries_start": str(R.index[0]), "industries_end": str(R.index[-1]),
                    "crsp_vintage": manifest["ind30"]["crsp_vintage"]}}
    md = []

    # ---------------- EDA ----------------
    excess = R.sub(rf, axis=0)
    plots.industry_sharpes(excess, FIG / "fig01_industry_sharpe.png")
    plots.correlation_heatmap(R, FIG / "fig02_industry_correlation.png")
    eda = pd.DataFrame({"ann_mean": R.mean() * 12, "ann_vol": R.std() * np.sqrt(12),
                        "sharpe": excess.mean() / excess.std() * np.sqrt(12),
                        "first_obs": R.apply(lambda c: str(c.first_valid_index()))})
    eda.to_csv(RES / "eda_industries.csv")
    corr = R.corr().values[~np.eye(30, dtype=bool)]
    out["eda"] = {"median_pairwise_corr": float(np.median(corr)), "missing_values": int(R.isna().sum().sum())}

    # ---------------- Canonical strategy ----------------
    cfg = Config()
    res = research.csmom(R, cfg)
    lo = research.csmom(R, cfg, long_only=True)
    ew = research.equal_weight_benchmark(R)
    idx = res.net.index
    series = {
        "Momentum L/S (net)": res.net, "Momentum L/S (gross)": res.gross,
        "Long-only winners, excess (net)": lo.net - rf.reindex(lo.net.index),
        "Equal-weight industries, excess": ew.net.reindex(idx) - rf.reindex(idx),
        "Market (Mkt-RF)": F["Mkt-RF"].reindex(idx), "UMD stock momentum (gross)": F["UMD"].reindex(idx),
    }
    perf_rows = []
    for name, s in series.items():
        for samp, x in samples(s.reindex(idx)).items():
            turn = res.turnover if "L/S" in name else lo.turnover if "Long-only" in name else None
            perf_rows.append({"strategy": name, "sample": samp, **metrics.summarize(x, turn)})
    perf = pd.DataFrame(perf_rows)
    perf.to_csv(RES / "performance_summary.csv", index=False)
    res.frame().to_csv(RES / "canonical_monthly_returns.csv")

    # H2: mean return tests
    h2 = []
    for samp, x in samples(res.net).items():
        t = stats.mean_test(x)
        h2.append({"sample": samp, "months": t.nobs, "mean_monthly": t.params["const"], "t_stat": t.tstat["const"],
                   "p_value": t.pvalue["const"], "nw_lags": t.lags})
    h2 = pd.DataFrame(h2)
    alphas = pd.concat([research.factor_regressions(x, F).assign(sample=s) for s, x in samples(res.net).items()])
    alphas.to_csv(RES / "factor_regressions.csv", index=False)

    # H1: Fama-MacBeth + quintiles
    sig = momentum_signal(R, 12, 1)
    slopes, _ = stats.fama_macbeth(sig, R)
    h1 = []
    for samp, x in samples(slopes).items():
        t = stats.mean_test(x)
        h1.append({"sample": samp, "months": t.nobs, "slope_monthly": t.params["const"], "t_stat": t.tstat["const"],
                   "p_value": t.pvalue["const"]})
    h1 = pd.DataFrame(h1)
    q = stats.quantile_returns(sig, R, 5)
    q_is, q_oos = in_sample(q).mean(), out_of_sample(q).mean()
    qtab = pd.DataFrame({"quintile": [f"Q{c}" for c in q.columns], "is_ann_mean": q_is.values * 12, "oos_ann_mean": q_oos.values * 12})
    hml = q[5] - q[1]
    qtab.to_csv(RES / "quintile_returns.csv", index=False)
    plots.quintile_bars(q_is, q_oos, FIG / "fig03_quintile_returns.png")

    # Bootstrap Sharpe CIs
    sr_fn = lambda a: a.mean() / a.std(ddof=1) * np.sqrt(12)
    boot = {}
    for samp, x in samples(res.net).items():
        b = stats.stationary_bootstrap(x.to_numpy(), sr_fn, n_boot=args.n_boot, mean_block=6, seed=42)
        boot[samp] = {"sharpe": float(sr_fn(x.to_numpy())), "ci_low": float(np.percentile(b, 2.5)),
                      "ci_high": float(np.percentile(b, 97.5)), "p_sharpe_le_0": float((b <= 0).mean())}
        if samp == "out_of_sample":
            plots.bootstrap_hist(b, sr_fn(x.to_numpy()), FIG / "fig11_bootstrap_sharpe_oos.png",
                                 "Stationary-bootstrap Sharpe, out-of-sample")
    out["bootstrap"] = boot

    plots.cumulative({"Industry momentum L/S, net of 10 bps": res.net, "Industry momentum L/S, gross": res.gross,
                      "UMD stock momentum (gross, reference)": F["UMD"].reindex(idx),
                      "Market excess return": F["Mkt-RF"].reindex(idx)},
                     FIG / "fig04_cumulative.png", "Cumulative performance, canonical 12-1 industry momentum")
    worst = res.net.nsmallest(3)
    plots.drawdowns({"Industry momentum L/S (net)": res.net, "Market excess": F["Mkt-RF"].reindex(idx)},
                    FIG / "fig05_drawdowns.png",
                    "Drawdowns (net). Worst momentum months came in sharp market rebounds:\n" + ", ".join(
                        f"{m.strftime('%b %Y')} (mkt {F.loc[m, 'Mkt-RF']:+.0%})" for m in worst.index))
    out["worst_months"] = [{"month": str(m), "strategy": float(v), "market_excess": float(F.loc[m, "Mkt-RF"])}
                           for m, v in res.net.nsmallest(6).items()]
    plots.rolling_sharpe({"Industry momentum L/S (net)": res.net, "Market excess": F["Mkt-RF"].reindex(idx)},
                         FIG / "fig06_rolling_sharpe.png")

    # ---------------- Sensitivity grid / overfitting ----------------
    configs = research.grid_configs()
    grid_net, grid_turn = research.run_grid(R, configs)
    table = research.grid_table(grid_net, configs)
    table["avg_turnover"] = [grid_turn[c.label].mean() for c in configs]
    table.to_csv(RES / "sensitivity_grid.csv", index=False)
    is_best = table.loc[table.is_sharpe.idxmax(), "label"]
    rho, rho_p = spearmanr(table.is_sharpe, table.oos_sharpe)
    is_trial_srs = [in_sample(grid_net[c.label]).dropna().pipe(lambda x: x.mean() / x.std()) for c in configs]
    dsr_best = stats.deflated_sharpe_ratio(in_sample(grid_net[is_best]), is_trial_srs)
    r_is = in_sample(res.net).dropna()
    psr_canon = stats.probabilistic_sharpe_ratio(r_is.mean() / r_is.std(), 0.0, len(r_is), r_is.skew(), r_is.kurt() + 3)
    canon_row = table.set_index("label").loc[cfg.label]
    best_row = table.set_index("label").loc[is_best]
    out["overfitting"] = {
        "n_configs": len(configs), "is_best": is_best, "is_best_is_sharpe": best_row.is_sharpe,
        "is_best_oos_sharpe": best_row.oos_sharpe, "canonical_is_sharpe": canon_row.is_sharpe,
        "canonical_oos_sharpe": canon_row.oos_sharpe, "spearman_is_oos": float(rho), "spearman_p": float(rho_p),
        "dsr_is_best": dsr_best, "psr_canonical_is_vs_0": psr_canon,
        "share_configs_oos_sharpe_positive": float((table.oos_sharpe > 0).mean()),
        "share_configs_is_sharpe_positive": float((table.is_sharpe > 0).mean()),
        "oos_rank_of_is_best": int(table.oos_sharpe.rank(ascending=False)[table.label == is_best].iloc[0]),
    }
    plots.sensitivity_heatmaps(table, FIG / "fig07_sensitivity_heatmap.png")
    plots.is_vs_oos(table, cfg.label, is_best, FIG / "fig08_is_vs_oos_grid.png", rho)

    wf, picks = research.walk_forward_selection(grid_net, min_train=240, test_size=60)
    picks.to_csv(RES / "walk_forward_picks.csv", index=False)
    canon_same = res.net.reindex(wf.index)
    out["walk_forward"] = {"start": str(wf.index[0]), "end": str(wf.index[-1]),
                           "wf_sharpe": metrics.sharpe_ratio(wf), "canonical_sharpe_same_period": metrics.sharpe_ratio(canon_same),
                           "wf_sharpe_oos": metrics.sharpe_ratio(out_of_sample(wf)),
                           "canonical_sharpe_oos": metrics.sharpe_ratio(out_of_sample(canon_same)),
                           "wf_ann_mean": metrics.annualized_mean(wf),
                           "canonical_ann_mean_same_period": metrics.annualized_mean(canon_same),
                           "diff_t_stat": stats.mean_test(wf - canon_same).tstat["const"],
                           "n_distinct_choices": int(picks.chosen.nunique())}

    # ---------------- ML extension ----------------
    scores, coefs = ml.walk_forward_scores(R, first_refit=pd.Period("1947-01", "M"), refit_every=12, alpha=1.0)
    coefs.to_csv(RES / "ridge_coefficients.csv", index=False)
    ml_res = run_backtest(cross_sectional_weights(scores, cfg.quantile), R, cfg.cost_bps)
    ml_net = ml_res.net.loc[pd.Period("1947-02", "M"):]
    c_same = res.net.reindex(ml_net.index)
    out["ml"] = {"start": str(ml_net.index[0]), "ridge_sharpe": metrics.sharpe_ratio(ml_net),
                 "canonical_sharpe_same_period": metrics.sharpe_ratio(c_same),
                 "ridge_sharpe_oos": metrics.sharpe_ratio(out_of_sample(ml_net)),
                 "canonical_sharpe_oos": metrics.sharpe_ratio(out_of_sample(c_same)),
                 "ridge_turnover": float(ml_res.turnover.mean()), "canonical_turnover": float(res.turnover.mean()),
                 "ridge_ann_mean": metrics.annualized_mean(ml_net),
                 "canonical_ann_mean_same_period": metrics.annualized_mean(c_same),
                 "diff_t_stat": stats.mean_test(ml_net - c_same).tstat["const"],
                 "mean_coefs": coefs[list(ml.FEATURES)].mean().to_dict()}

    # ---------------- Time-series momentum ----------------
    ts = research.tsmom(R, rf)
    ts_rows = []
    for name, rr in ts.items():
        for samp, x in samples(rr.net).items():
            ts_rows.append({"strategy": name, "sample": samp, **metrics.summarize(x, rr.turnover)})
    ts_tab = pd.DataFrame(ts_rows)
    ts_tab.to_csv(RES / "tsmom_summary.csv", index=False)
    pooled = research.pooled_ts_predictability(R, rf)
    diff = ts["tsmom"].net - ts["always_long"].net.reindex(ts["tsmom"].net.index)
    ts_alpha = research.factor_regressions(ts["tsmom"].net, F)
    out["tsmom"] = {"minus_always_long_ann_mean": metrics.annualized_mean(diff.dropna()),
                    "minus_always_long_t": stats.mean_test(diff.dropna()).tstat["const"],"pooled_signed_return_t": pooled.tstat["const"], "pooled_p": pooled.pvalue["const"],
                    "alpha_capm_ann": float(ts_alpha.loc[0, "alpha_ann"]), "alpha_capm_t": float(ts_alpha.loc[0, "alpha_t"]),
                    "beta_capm": float(ts_alpha.loc[0, "beta_Mkt-RF"])}
    plots.cumulative({"TSMOM (vol-scaled, net)": ts["tsmom"].net, "Always-long control (same scaling, net)": ts["always_long"].net,
                      "Market excess return": F["Mkt-RF"].reindex(ts["tsmom"].net.index)},
                     FIG / "fig10_tsmom.png", "Time-series momentum vs always-long control (30 industries)")

    # ---------------- Robustness ----------------
    rob = []
    for n in (10, 30, 49):
        for wgt in ("vw", "ew"):
            Rn = data.load_industries(n, wgt, RAW).loc[: F.index[-1]]
            rn = research.csmom(Rn, cfg).net
            for samp, x in samples(rn).items():
                t = stats.mean_test(x)
                rob.append({"universe": f"{n} industries", "weighting": wgt.upper(), "sample": samp,
                            "ann_mean": metrics.annualized_mean(x), "sharpe": metrics.sharpe_ratio(x),
                            "t_stat": t.tstat["const"], "max_drawdown": metrics.max_drawdown(x)})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robustness_universes.csv", index=False)

    sub = research.subperiod_table(res.net, [("1927-08", "1945-12"), ("1946-01", "1969-12"), ("1970-01", "1989-12"),
                                             ("1990-01", "2008-12"), ("2009-01", "2026-09")])
    sub.to_csv(RES / "subperiods.csv", index=False)
    no_jan = res.net[res.net.index.month != 1]
    jan = res.net[res.net.index.month == 1]
    bear = research.bear_market_conditioning(res.net, F)
    costs = research.cost_sensitivity(R, cfg, [0, 5, 10, 25, 50, 100])
    costs.to_csv(RES / "cost_sensitivity.csv", index=False)
    plots.cost_curve(costs, FIG / "fig09_cost_sensitivity.png")
    out["robustness"] = {
        "ex_january_sharpe": metrics.sharpe_ratio(no_jan), "january_mean_monthly": float(jan.mean()),
        "january_t": stats.mean_test(jan).tstat["const"],
        "bear_intercept_monthly": bear.params["const"], "bear_coef_monthly": bear.params["bear"],
        "bear_coef_t": bear.tstat["bear"], "bear_share_of_months": float(
            (np.expm1(np.log1p(F["Mkt-RF"] + F["RF"]).rolling(24).sum()) < 0).shift(1).reindex(res.net.index).mean()),
        "corr_with_umd": float(res.net.corr(F["UMD"].reindex(idx))),
        "breakeven_cost_bps_full": research.breakeven_cost_bps(res),
        "breakeven_cost_bps_oos": float(out_of_sample(res.gross).mean() / out_of_sample(res.turnover).mean() * 1e4),
        "avg_monthly_turnover": float(res.turnover.mean()),
    }

    # ---------------- Write outputs ----------------
    out["hypotheses"] = {"H1_fama_macbeth": h1.to_dict("records"), "H2_mean_return": h2.to_dict("records")}
    out["quintile_hml"] = {s: {"ann_mean": float(x.mean() * 12), "t": float(stats.mean_test(x).tstat["const"])}
                           for s, x in samples(hml).items()}
    out["runtime_seconds"] = round(time.time() - t0, 1)
    (RES / "summary.json").write_text(json.dumps(out, indent=2, default=float) + "\n")

    def perf_md(df):
        cols = ["strategy", "sample", "months", "ann_mean", "ann_vol", "sharpe", "max_drawdown", "skew"]
        return md_table(df[cols], PCT)

    md += [
        "# Results (auto-generated by `scripts/run_all.py` — do not edit by hand)", "",
        f"Data: Kenneth R. French Data Library, CRSP vintage {out['data']['crsp_vintage']}; 30 value-weighted industry "
        f"portfolios {out['data']['industries_start']} to {out['data']['industries_end']}. In-sample: realised months "
        f"through {IS_END}; out-of-sample: {OOS_START} onward. Canonical spec `{cfg.label}`, {cfg.cost_bps:g} bps one-way cost.", "",
        "## H1 — Does past 12-1 return predict next-month industry returns? (Fama-MacBeth)", "",
        "Slope = next-month return spread per 1 cross-sectional SD of signal rank. Newey-West t-statistics.", "",
        md_table(h1, {"slope_monthly": "pct", "p_value": "p", "t_stat": "f2"}), "",
        "### Quintile portfolios (equal-weighted within quintile, gross)", "",
        md_table(qtab, {"is_ann_mean": "pct", "oos_ann_mean": "pct"}), "",
        f"Q5–Q1 annualised: full {out['quintile_hml']['full']['ann_mean']*100:.2f}% (t={out['quintile_hml']['full']['t']:.2f}); "
        f"in-sample {out['quintile_hml']['in_sample']['ann_mean']*100:.2f}% (t={out['quintile_hml']['in_sample']['t']:.2f}); "
        f"out-of-sample {out['quintile_hml']['out_of_sample']['ann_mean']*100:.2f}% (t={out['quintile_hml']['out_of_sample']['t']:.2f}).", "",
        "## H2 — Is the long-short strategy profitable after costs?", "",
        md_table(h2, {"mean_monthly": "pct", "p_value": "p", "t_stat": "f2"}), "",
        "### Performance summary", "", perf_md(perf), "",
        "### Factor regressions (net returns, Newey-West)", "",
        md_table(alphas[["sample", "model", "alpha_ann", "alpha_t", "alpha_p", "beta_Mkt-RF", "r2", "nobs"]],
                 {**PCT, "alpha_p": "p", "alpha_t": "f2", "beta_Mkt-RF": "f2", "r2": "f2"}), "",
        "### Stationary-bootstrap 95% CI for the net Sharpe ratio", "",
        md_table(pd.DataFrame([{"sample": k, **v} for k, v in boot.items()]), {"p_sharpe_le_0": "p"}), "",
        "## H3 — Overfitting: parameter search, deflated Sharpe, walk-forward", "",
        "```json", json.dumps(out["overfitting"], indent=2, default=float), "```", "",
        "Walk-forward selection (expanding window, 240-month minimum, 60-month test folds):", "",
        "```json", json.dumps(out["walk_forward"], indent=2, default=float), "```", "",
        "Walk-forward ridge combining horizons (refit annually from 1947):", "",
        "```json", json.dumps(out["ml"], indent=2, default=float), "```", "",
        "## H4 — Time-series momentum", "",
        md_table(ts_tab[["strategy", "sample", "months", "ann_mean", "ann_vol", "sharpe", "max_drawdown", "avg_monthly_turnover"]], PCT), "",
        "```json", json.dumps(out["tsmom"], indent=2, default=float), "```", "",
        "## Robustness", "", "### Universe and weighting", "",
        md_table(rob, {**PCT, "t_stat": "f2", "sharpe": "f2"}), "",
        "### Subperiods (canonical, net)", "", md_table(sub, {**PCT, "t_mean": "f2", "sharpe": "f2"}), "",
        "### Transaction costs", "", md_table(costs, {**PCT, "sharpe": "f2"}), "",
        "### Other checks", "", "```json", json.dumps(out["robustness"], indent=2, default=float), "```", "",
        f"_Runtime: {out['runtime_seconds']} s._",
    ]
    (ROOT / "reports" / "RESULTS.md").write_text("\n".join(md) + "\n")
    print(json.dumps({k: out[k] for k in ["overfitting", "walk_forward", "ml", "tsmom", "robustness", "bootstrap"]},
                     indent=1, default=float))
    print(h1.to_string(), "\n", h2.to_string())
    print(perf[perf.strategy.str.contains("L/S|Market|UMD")][["strategy", "sample", "ann_mean", "sharpe", "max_drawdown"]].to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
