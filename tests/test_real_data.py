"""Regression tests against the downloaded Ken French files. Skipped when
``data/raw`` is absent (e.g. in CI), so the unit suite never needs the network."""
import json
from pathlib import Path

import numpy as np
import pytest

from qir import data, metrics, research

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
pytestmark = pytest.mark.skipif(not (RAW / data.DATASETS["ind30"]).exists(), reason="raw data not downloaded")


def test_industry_file_shape():
    R = data.load_industries(30, "vw", RAW)
    assert R.shape[1] == 30 and str(R.index[0]) == "1926-07"
    assert R.index.is_monotonic_increasing and not R.index.duplicated().any()
    assert R.abs().max().max() < 1.5  # decimal, not percent


def test_factors_align():
    F = data.load_factors(RAW)
    assert {"Mkt-RF", "SMB", "HML", "RF", "UMD"} <= set(F.columns)
    assert F["RF"].between(-0.01, 0.02).all()


def test_manifest_hashes_match_files():
    manifest = json.loads((ROOT / "data" / "MANIFEST.json").read_text())
    for name, meta in manifest.items():
        assert data._sha256(RAW / meta["file"]) == meta["sha256"], f"{name} changed since results were produced"


def test_canonical_result_reproduces_committed_summary():
    summary = json.loads((ROOT / "results" / "summary.json").read_text())
    F = data.load_factors(RAW)
    R = data.load_industries(30, "vw", RAW).loc[: F.index[-1]]
    res = research.csmom(R)
    assert metrics.sharpe_ratio(res.net) == pytest.approx(summary["bootstrap"]["full"]["sharpe"], rel=1e-9)
