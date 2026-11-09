"""Matplotlib figures for the research report (static PNGs)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from .metrics import drawdown  # noqa: E402

BLUE, ORANGE, AQUA, VIOLET, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#8a8984"
INK, MUTED = "#0b0b0b", "#52514e"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#e34948", "#efeeea", "#2a78d6"])
SPLIT = pd.Period("1990-01", "M")

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": "#b9b8b2", "axes.labelcolor": MUTED, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.grid": True,
    "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "legend.frameon": False, "lines.linewidth": 1.6, "axes.axisbelow": True,
})


def _ts(s: pd.Series) -> pd.Series:
    out = s.copy()
    out.index = s.index.to_timestamp(how="end") if isinstance(s.index, pd.PeriodIndex) else s.index
    return out


def _split_line(ax, label=True):
    ax.axvline(SPLIT.to_timestamp(), color=GRAY, lw=1, ls="--")
    if label:
        ax.text(SPLIT.to_timestamp(), ax.get_ylim()[1], "  out-of-sample →", color=MUTED, va="top", fontsize=9)


def _save(fig, path: Path):
    fig.savefig(path)
    plt.close(fig)


def industry_sharpes(excess: pd.DataFrame, path: Path):
    sr = (excess.mean() / excess.std() * np.sqrt(12)).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(sr.index, sr.values, color=BLUE, height=0.7)
    ax.set_xlabel("Annualised Sharpe ratio (excess of T-bills)")
    ax.set_title(f"30 industries, {excess.index[0]} to {excess.index[-1]}: buy-and-hold Sharpe")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def correlation_heatmap(returns: pd.DataFrame, path: Path):
    c = returns.corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(c.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(c)), c.columns, fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Correlation of monthly returns")
    off = c.values[~np.eye(len(c), dtype=bool)]
    ax.set_title(f"Industry correlations are high (median off-diagonal {np.median(off):.2f})")
    _save(fig, path)


def quintile_bars(q_is: pd.Series, q_oos: pd.Series, path: Path):
    x = np.arange(len(q_is))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.2, q_is.values * 1200, 0.38, color=BLUE, label="In-sample (1927–1989)")
    ax.bar(x + 0.2, q_oos.values * 1200, 0.38, color=ORANGE, label="Out-of-sample (1990–2026)")
    ax.set_xticks(x, [f"Q{i}" + (" (losers)" if i == 1 else " (winners)" if i == len(x) else "") for i in q_is.index])
    ax.set_ylabel("Mean next-month return, % annualised")
    ax.set_title("Next-month return by 12-1 momentum quintile")
    ax.legend()
    _save(fig, path)


def cumulative(series: Dict[str, pd.Series], path: Path, title: str):
    colors = [BLUE, ORANGE, AQUA, GRAY, VIOLET]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for (name, s), col in zip(series.items(), colors):
        w = np.log((1 + _ts(s.dropna())).cumprod())
        ax.plot(w.index, w.values, color=col, lw=1.4 if col != GRAY else 1.2, label=name)
    ax.set_ylabel("Cumulative log wealth (start = 0)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    _split_line(ax)
    _save(fig, path)


def drawdowns(series: Dict[str, pd.Series], path: Path, title: str = "Drawdowns (net of costs)"):
    colors = [BLUE, GRAY, ORANGE]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for (name, s), col in zip(series.items(), colors):
        d = _ts(drawdown(s.dropna()))
        ax.plot(d.index, d.values * 100, color=col, lw=1.1, label=name)
    ax.set_ylabel("Drawdown, %")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right")
    _split_line(ax, label=False)
    _save(fig, path)


def rolling_sharpe(series: Dict[str, pd.Series], path: Path, window: int = 120):
    colors = [BLUE, GRAY]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for (name, s), col in zip(series.items(), colors):
        r = _ts(s.dropna())
        rs = r.rolling(window).mean() / r.rolling(window).std() * np.sqrt(12)
        ax.plot(rs.index, rs.values, color=col, lw=1.4, label=name)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylabel("Trailing 10-year Sharpe")
    ax.set_title("Rolling 10-year Sharpe ratio")
    ax.legend(loc="upper right")
    _split_line(ax, label=False)
    _save(fig, path)


def sensitivity_heatmaps(table: pd.DataFrame, path: Path, skip: int = 1, quantile: float = 0.2):
    sub = table[(table["skip"] == skip) & (table["quantile"] == quantile)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    vmax = np.nanmax(np.abs(sub[["is_sharpe", "oos_sharpe"]].values))
    norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
    for ax, col, ttl in [(axes[0], "is_sharpe", "In-sample 1927–1989"), (axes[1], "oos_sharpe", "Out-of-sample 1990–2026")]:
        piv = sub.pivot(index="lookback", columns="holding", values=col)
        im = ax.imshow(piv.values, cmap=DIVERGING, norm=norm, aspect="auto")
        ax.set_xticks(range(piv.shape[1]), [f"K={k}" for k in piv.columns])
        ax.set_yticks(range(piv.shape[0]), [f"L={l}" for l in piv.index])
        ax.grid(False)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=9, color=INK)
        ax.set_title(ttl)
    axes[0].set_ylabel("Lookback (months)")
    fig.colorbar(im, ax=axes, shrink=0.85, label="Net Sharpe (10 bps)")
    fig.suptitle(f"Sensitivity: lookback × holding period (skip={skip}, top/bottom {quantile:.0%})",
                 x=0.06, y=1.04, ha="left", fontweight="bold")
    _save(fig, path)


def is_vs_oos(table: pd.DataFrame, canonical: str, is_best: str, path: Path, rho: float):
    fig, ax = plt.subplots(figsize=(6.2, 5))
    ax.scatter(table.is_sharpe, table.oos_sharpe, s=14, color=GRAY, alpha=0.7, label=f"All {len(table)} configurations")
    for lab, col, name in [(canonical, BLUE, "Canonical 12-1 (pre-specified)"), (is_best, ORANGE, "Best in-sample")]:
        row = table.set_index("label").loc[lab]
        ax.scatter(row.is_sharpe, row.oos_sharpe, s=70, color=col, edgecolor="white", linewidth=1.5, zorder=3, label=name)
    lim = [min(table.is_sharpe.min(), table.oos_sharpe.min()) - 0.05, max(table.is_sharpe.max(), table.oos_sharpe.max()) + 0.05]
    ax.plot(lim, lim, color="#c9c8c2", lw=1, ls=":")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlabel("In-sample net Sharpe (1927–1989)")
    ax.set_ylabel("Out-of-sample net Sharpe (1990–2026)")
    ax.set_title(f"In- vs out-of-sample Sharpe, {len(table)} configs (Spearman ρ = {rho:.2f})")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, path)


def cost_curve(costs: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for sample, col, lab in [("in_sample", BLUE, "In-sample"), ("out_of_sample", ORANGE, "Out-of-sample"), ("full", GRAY, "Full sample")]:
        s = costs[costs["sample"] == sample]
        ax.plot(s.cost_bps, s.sharpe, marker="o", ms=5, color=col, label=lab)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlabel("One-way transaction cost (bps of notional traded)")
    ax.set_ylabel("Net Sharpe ratio")
    ax.set_title("Canonical strategy: Sharpe vs transaction cost")
    ax.legend()
    _save(fig, path)


def bootstrap_hist(boot: np.ndarray, observed: float, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(boot, bins=60, color=BLUE, alpha=0.85)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    for v in (lo, hi):
        ax.axvline(v, color=MUTED, ls="--", lw=1)
    ax.axvline(observed, color=ORANGE, lw=2, label=f"Observed {observed:.2f}")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Annualised Sharpe ratio")
    ax.set_title(f"{title}: 95% CI [{lo:.2f}, {hi:.2f}]")
    ax.legend()
    ax.grid(axis="x", visible=False)
    _save(fig, path)
