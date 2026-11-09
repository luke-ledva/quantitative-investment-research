"""Minimal Markdown table rendering (avoids a tabulate dependency)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def fmt(v, kind: str = "f3") -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        if kind == "pct":
            return f"{v * 100:.2f}%"
        if kind == "f2":
            return f"{v:.2f}"
        if kind == "p":
            return f"{v:.3f}" if v >= 0.001 else "<0.001"
        return f"{v:.3f}"
    return str(v)


def md_table(df: pd.DataFrame, formats: dict = None) -> str:
    formats = formats or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c], formats.get(c, "f3")) for c in cols) + " |")
    return "\n".join(lines)
