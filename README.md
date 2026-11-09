# Does Momentum Predict Industry Returns?

A reproducible test of cross-sectional and time-series momentum in U.S. industry portfolios, 1926–2026, using free data from the Kenneth R. French Data Library. The code is written to be audited. Signals are causal by construction and checked by tests. Statistical tests use Newey-West standard errors. The out-of-sample period is held out until the end. The parameter search is reported in full, including deflated Sharpe ratios.

**Short answer:** yes, but the effect is weaker than the in-sample numbers suggest. Past 12-month industry returns predict next-month returns both in and out of sample. As a stand-alone strategy, though, industry momentum is largely explained by stock-level momentum. Since 1990 its Sharpe ratio is below simply holding the market. It has not been statistically significant on its own since 2009, and it suffers crashes in sharp market rebounds.

| | In-sample<br>1927–1989 | Out-of-sample<br>1990–2026 |
|---|---|---|
| Fama-MacBeth slope (next-month return per 1 SD of signal) | 0.25%/mo, t = 4.58 | 0.21%/mo, t = 2.59 |
| Winner-minus-loser quintile spread (annualised, gross) | 7.8%, t = 4.03 | 7.5%, t = 2.49 |
| Long-short net Sharpe (10 bps costs) | 0.44 | 0.35 (bootstrap 95% CI 0.04–0.69) |
| Market (Mkt-RF) Sharpe, same period | 0.39 | 0.59 |
| CAPM alpha, net (annualised) | 8.3%, t = 5.02 | 7.8%, t = 2.69 |
| Alpha after adding the UMD stock-momentum factor | −0.6%, t = −0.45 | 0.9%, t = 0.43 |
| Maximum drawdown, net | −80% (1932–40) | −57% (2008–11) |

All numbers are produced by `scripts/run_all.py`. The full output is in [`reports/RESULTS.md`](reports/RESULTS.md), with machine-readable tables in [`results/`](results/).

---

## 1. Research design

### Hypotheses

The canonical specification was fixed **before any results were inspected**: 12-1 momentum, top and bottom 20% of 30 industries, monthly rebalancing, 10 bps one-way cost. The sample split was also fixed in advance: realised months through 1989 are in-sample and 1990 onward is out-of-sample. Jegadeesh & Titman (1993) used data through 1989, so 1990+ is roughly "post-publication".

| | Hypothesis | Test |
|---|---|---|
| **H1** | An industry's past return (months t-11…t-1) predicts its return in month t+1 relative to other industries. | Monthly Fama-MacBeth regressions on rank-standardised signal. Quintile sorts. Newey-West t-statistics. |
| **H2** | A dollar-neutral winner-minus-loser portfolio earns a positive return after transaction costs, not explained by known factors. | HAC mean test. CAPM, FF3 and FF3+UMD alphas. Stationary-bootstrap Sharpe CI. |
| **H3** | The in-sample result is not an artefact of parameter search. | 144-configuration grid. In-sample vs out-of-sample rank correlation. Deflated Sharpe ratio. Walk-forward selection. Walk-forward ridge regression. |
| **H4** | An industry's own past 12-month excess return predicts the sign of its next-month excess return (time-series momentum). | Pooled signed-return test. Volatility-scaled TSMOM vs an always-long control with identical scaling. |

### Data

| Dataset | Use | Coverage |
|---|---|---|
| 30 Industry Portfolios (value- and equal-weighted) | Primary universe | 1926-07 to 2026-09 |
| 10 and 49 Industry Portfolios | Robustness | 1926-07 to 2026-09 |
| Fama-French 3 Factors + RF | Benchmarks, risk-free rate, alphas | 1926-07 to 2026-09 |
| Momentum factor (UMD) | Benchmark: stock-level momentum | 1927-01 to 2026-09 |

Source: [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), CRSP vintage 202609. Files are downloaded by the pipeline and not committed. Their SHA-256 hashes are recorded in [`data/MANIFEST.json`](data/MANIFEST.json), and a test fails if the local files differ from the ones that produced the committed results.

**Why industries instead of individual stocks?** Free stock-level data is survivorship-biased: delisted stocks vanish from Yahoo Finance and similar sources. French's industry portfolios are built from *all* CRSP common stocks, including firms that later delisted, so the main source of survivorship bias is handled at the portfolio level. Industry portfolios are also close to tradable today through sector ETFs. That makes transaction-cost assumptions more defensible than for small-cap single stocks.

**Known limitations:**
- **Not point-in-time.** French revises the library whenever CRSP is updated. The 1950 numbers here are not exactly the numbers an investor had in 1950.
- **The industry taxonomy is a modern construct** applied backwards to 1926.
- **Few assets.** With only 30 industries, each quintile holds 6 of them.
- **Not tradable before ~1998.** Industry portfolios could not be traded cheaply before sector ETFs existed, so pre-1990 cost assumptions are optimistic (see the cost sensitivity in §2).

### Method

**Timing convention.** A signal labelled month *t* uses only returns realised in months ≤ *t*. Weights chosen at the close of *t* earn returns in *t+1*. The backtester enforces this, and tests check it: perturbing returns from month *T* onward must leave every signal and every P&L figure before *T* unchanged.

**Signal.** `mom(L, S)_t = Π(1 + r_{t-k}) − 1` for k = S … L−1. The canonical "12-1" signal is L = 12, S = 1: the 11 months from t-11 to t-1, skipping the most recent month.

**Portfolio.** The top k industries get +1/k each and the bottom k get −1/k each, where k = ⌊0.2·N⌋. The portfolio is dollar-neutral with gross exposure 2.

**Turnover and costs.** Turnover at each rebalance is `Σ|w_t − w̃_t|`, where `w̃` are last month's weights after drifting with realised returns. Cost = turnover × c bps, charged to the following month's return. Canonical turnover averages 98% of NAV per month (out of a maximum of 400% for a 2× gross book).

**Inference.**
- Newey-West HAC standard errors with the Bartlett kernel and plug-in lag selection, implemented in NumPy and unit-tested against White HC0.
- Politis-Romano stationary bootstrap (mean block length 6, 5,000 resamples) for Sharpe ratio confidence intervals.
- Probabilistic and Deflated Sharpe Ratios (Bailey & López de Prado) to adjust for the number of configurations searched.

---

## 2. Results

### H1: The signal predicts returns, in and out of sample

![Quintile returns](reports/figures/fig03_quintile_returns.png)

Next-month returns rise monotonically across momentum quintiles in both periods. Losers earn 8.4–8.7% annualised and winners 16.0–16.5%. The Fama-MacBeth slope barely decays out-of-sample (0.25% to 0.21% per month per SD of signal) and stays significant (t = 2.59, p = 0.010).

### H2: Profitable after costs, but spanned by stock momentum

![Cumulative performance](reports/figures/fig04_cumulative.png)

- **Profitable after costs.** Net of 10 bps costs, the long-short portfolio earns 0.55% per month over 1927–2026 (t = 3.92) and 0.53% out-of-sample (t = 2.08, p = 0.038). The out-of-sample bootstrap 95% CI for the Sharpe ratio is [0.04, 0.69]: positive, but wide.
- **A diversifier, not a stand-alone strategy.** The strategy has a slightly negative market beta (−0.19), so its CAPM alpha is large: 8.2% per year, t = 5.45. But from 1990 on, its Sharpe ratio (0.35) is *lower* than the market's (0.59). Its value is as a diversifier.
- **Spanned by stock momentum (a negative finding).** Adding UMD, the stock-level momentum factor, drives alpha to zero: −0.0% per year, t = −0.00, R² = 0.63, correlation with UMD 0.79. Over this sample, industry momentum adds nothing beyond stock-level momentum. That runs against the original Moskowitz & Grinblatt (1999) framing, in which industry momentum was argued to drive stock momentum.

![Drawdowns](reports/figures/fig05_drawdowns.png)

**Crash risk.** The strategy has heavy left tails (skew −1.77). Its worst months came during violent market rebounds: August 1932 (−48% while the market rose 37%), July 1932 (−34%) and April 2009 (−33%). In those rebounds, last year's losers, which the strategy is short, rally hardest. A Daniel & Moskowitz (2016)-style test confirms the pattern. When the trailing 24-month market return is negative (16% of months), the strategy's next-month return is 1.29% lower (t = −2.33).

![Rolling Sharpe](reports/figures/fig06_rolling_sharpe.png)

**Decay.** Net Sharpe by subperiod:

| Period | Net Sharpe | t |
|---|---|---|
| 1946–69 | 0.94 | 4.76 |
| 1970–89 | 0.48 | 2.19 |
| 1990–2008 | 0.42 | 1.83 |
| 2009–2026 | 0.29 | 1.16 |

The post-2009 result alone is not statistically distinguishable from zero.

### H3: Overfitting checks

![IS vs OOS](reports/figures/fig08_is_vs_oos_grid.png)

The grid covers 144 configurations:
- Lookback L ∈ {3, 6, 9, 12, 18, 24}
- Skip S ∈ {0, 1}
- Quantile ∈ {10%, 20%, 30%, 50%}
- Holding period K ∈ {1, 3, 6}

Findings:
- **Rankings carry over to the out-of-sample period.** The in-sample ranking of configurations predicts the out-of-sample ranking well (Spearman ρ = 0.87), and 95% of configurations have a positive out-of-sample Sharpe. The effect is a broad region of parameter space, not one tuned point. Nearly every configuration's Sharpe is lower out-of-sample (points below the 45° line). That is the expected shrinkage from in-sample selection plus decay.
- **The best in-sample configuration fails the multiple-testing hurdle.** The best in-sample configuration (L12-S0-q0.3-K1, IS Sharpe 0.58) has a **Deflated Sharpe Ratio of 0.92**. That is below the 0.95 threshold, so once the search over 144 trials is accounted for, its in-sample Sharpe is not significant at 5%. It went on to have the highest out-of-sample Sharpe (0.42), but that could not have been known in advance. The pre-specified canonical configuration has a Probabilistic Sharpe Ratio of 0.998 against zero.
- **Skipping the most recent month does not help for industries.** S = 0 outperforms S = 1, consistent with industries lacking the one-month reversal seen in individual stocks. The walk-forward ridge also puts a *positive* weight on last month's return.
- **Walk-forward parameter selection beat the canonical spec on Sharpe but not on return.** It used sklearn `TimeSeriesSplit` with an expanding window, a 20-year minimum and 5-year test folds. From 1951 on it reached a Sharpe of 0.51 vs 0.48 for the canonical spec, by moving to wider quantiles. Its mean return was lower (6.0% vs 7.2%; difference t = −1.71). It settled on L12-S0-q0.3-K1 from 1976 onward.
- **Walk-forward ridge regression gave no significant improvement.** It combined five horizons (1-0, 3-1, 6-1, 12-1, 24-12) and was refit annually on past data only from 1947. Its Sharpe was 0.60 vs 0.48 (out-of-sample 0.45 vs 0.35), but the mean-return difference is insignificant (t = 0.30), and it trades twice as much (202% vs 98% monthly turnover).

![Sensitivity heatmap](reports/figures/fig07_sensitivity_heatmap.png)

### H4: Time-series momentum works as market timing, not as a better long position

![TSMOM](reports/figures/fig10_tsmom.png)

- **Positive predictability.** Each industry's own trailing 12-month excess return predicts the sign of its next-month excess return (pooled t = 4.19).
- **Not better than staying long.** Volatility-scaled TSMOM has a lower Sharpe than an always-long portfolio with identical volatility scaling: 0.44 vs 0.52 (difference −1.5% per year, t = −1.34). Industry returns are highly correlated (median pairwise ρ = 0.66), so TSMOM on industries is mostly a timing rule on the equity market.
- **What it does buy.** Its value is a near-zero market beta (−0.005), a CAPM alpha of 3.1% per year (t = 3.72) and a much smaller maximum drawdown (−28% vs −45%).

### Robustness

| Check | Result |
|---|---|
| 10 / 30 / 49 industries, value-weighted | Out-of-sample Sharpe 0.27 / 0.35 / 0.36. The 10-industry version is not significant at 5% out-of-sample (t = 1.69). |
| Equal-weighted industry returns | Stronger (30-industry Sharpe 0.67), but equal-weighting overweights small, costly-to-trade stocks. Reported, not preferred. |
| Transaction costs | Breakeven ≈ 66 bps one-way (62 bps out-of-sample). Sharpe 0.30 at 25 bps, 0.11 at 50 bps, negative at 100 bps. |
| January seasonality | No January effect: January mean ≈ 0 (t = −0.15). Sharpe excluding January 0.45. |

![Cost sensitivity](reports/figures/fig09_cost_sensitivity.png)

---

## 3. Biases and how they are handled

| Risk | Treatment | Residual concern |
|---|---|---|
| **Look-ahead bias** | One-month lag between signal and holding period, enforced in the backtester. Volatility estimates use trailing data only. Tests confirm that future returns cannot change past signals or P&L. | The data itself is not point-in-time (CRSP revisions). The effect on monthly industry returns is likely small but unmeasured. |
| **Survivorship bias** | Industry portfolios include all CRSP stocks, including later delistings. Industries with missing history (some of the 49) enter only once data exists. | The set of 30 industries is defined with hindsight. |
| **Data leakage (ML)** | Features are cross-sectional ranks at month *t*. A training row is usable only once its target month has been realised: at refit date T, training uses formation months ≤ T−1. Tested explicitly. | None identified. |
| **Overfitting** | Pre-specified canonical model. Full grid reported. Deflated Sharpe ratio. Walk-forward selection. | The DSR treats the 144 correlated trials as independent, which makes it conservative. |
| **Literature-level data snooping** | Momentum was chosen *because* it is known to work, so even 1990–2026 is not a truly blind test: many papers documented it after 1993. | This is the biggest caveat. The decay after 2009 is consistent with McLean & Pontiff (2016). |
| **Implementability** | Costs charged on drift-adjusted turnover. Cost sensitivity reported. | No shorting costs, financing spread or market impact. Industry portfolios were not tradable before sector ETFs. |

## 4. What I would do next

1. Use point-in-time stock-level data (CRSP via WRDS) to test whether industry momentum survives within-industry neutralisation, and the reverse.
2. Add risk-managed momentum (Barroso & Santa-Clara 2015): scale exposure by trailing realised volatility to reduce the 1932 and 2009 crashes. Test whether the improvement survives out-of-sample.
3. Run cross-asset time-series momentum on futures (commodities, rates, FX), where the asset correlations are low enough for TSMOM to be more than market timing.
4. Formally test Sharpe ratio differences (Ledoit & Wolf 2008) instead of comparing point estimates.

---

## Reproduce

Requires Python ≥ 3.9 and an internet connection for the first run (under 1 MB of data).

```bash
git clone https://github.com/luke-ledva/quantitative-investment-research.git
cd quantitative-investment-research
make setup      # creates .venv and installs pinned dependencies
make test       # 36 tests; real-data tests skip if data/ is absent
make results    # downloads data, runs everything (~5 s), writes results/ and reports/
```

Without `make`: `pip install --upgrade pip && pip install -r requirements.txt && pip install -e . --no-deps && pytest && python scripts/run_all.py`.

## Repository layout

```
src/qir/
  data.py        Download + parse Ken French CSVs; SHA-256 manifest
  signals.py     Momentum, time-series momentum, trailing volatility (causal)
  portfolio.py   Quantile long-short, overlapping holding periods, vol-scaled TSMOM
  backtest.py    Vectorised backtest: drift-adjusted turnover, costs, timing
  metrics.py     Sharpe, Sortino, CAGR, drawdown, summary statistics
  stats.py       Newey-West OLS, Fama-MacBeth, quintile sorts, stationary bootstrap, PSR/DSR
  research.py    Experiments: grid, walk-forward, factor regressions, TSMOM, robustness
  ml.py          Walk-forward ridge across momentum horizons (leakage-controlled)
  plots.py       Figures
scripts/run_all.py   End-to-end pipeline -> results/, reports/
tests/               Unit tests (synthetic data with known answers) + real-data regression tests
results/             CSV/JSON outputs of the last run
reports/             RESULTS.md and figures
```

**Tests.** The suite covers parser correctness, signal arithmetic and the no-look-ahead property, portfolio construction, backtest timing and turnover arithmetic, and metrics on hand-computed examples. It also covers Newey-West vs White equivalence at lag 0, Fama-MacBeth recovery of a planted slope, and bootstrap calibration. End-to-end, the pipeline must detect momentum planted in synthetic data, must not flag pure noise, and the walk-forward and ML procedures must never train on the future.

## References

- Jegadeesh, N. & Titman, S. (1993). Returns to buying winners and selling losers. *Journal of Finance*.
- Moskowitz, T. & Grinblatt, M. (1999). Do industries explain momentum? *Journal of Finance*.
- Moskowitz, T., Ooi, Y. H. & Pedersen, L. H. (2012). Time series momentum. *Journal of Financial Economics*.
- Daniel, K. & Moskowitz, T. (2016). Momentum crashes. *Journal of Financial Economics*.
- McLean, R. D. & Pontiff, J. (2016). Does academic research destroy stock return predictability? *Journal of Finance*.
- Bailey, D. & López de Prado, M. (2014). The deflated Sharpe ratio. *Journal of Portfolio Management*.
- Newey, W. & West, K. (1987); Politis, D. & Romano, J. (1994); Fama, E. & MacBeth, J. (1973).

Data: Kenneth R. French Data Library. Code: MIT License.
