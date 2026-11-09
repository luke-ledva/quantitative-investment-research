import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from qir import data

SAMPLE = """This file was created by CMPT_IND_RETS using the 202609 CRSP database.
Missing data are indicated by -99.99 or -999.


  Average Value Weighted Returns -- Monthly
,Food ,Beer ,Smoke
192607,   0.53,  -5.19,   1.29
192608,   2.62,  27.03, -99.99
192609,   1.16,   4.02,   1.26

  Average Equal Weighted Returns -- Monthly
,Food ,Beer ,Smoke
192607,   1.00,   2.00,   3.00
192608,   4.00,   5.00,   6.00
192609,   7.00,   8.00,   -999

  Average Value Weighted Returns -- Annual
,Food ,Beer ,Smoke
  1927,  10.0,  20.0,  30.0
"""

FACTORS = """This file was created using the 202609 CRSP database.

,Mkt-RF,SMB,HML,RF
192607,   2.89,  -2.42,  -2.75,   0.22
192608,   2.64,  -1.44,   4.13,   0.25

 Annual Factors: January-December 
,Mkt-RF,SMB,HML,RF
  1927,  29.47,  -2.04,  -3.38,   3.12
"""


def test_parse_sections_finds_all_sections():
    secs = data.parse_sections(SAMPLE)
    assert [t for t, _ in secs] == [
        "Average Value Weighted Returns -- Monthly",
        "Average Equal Weighted Returns -- Monthly",
        "Average Value Weighted Returns -- Annual",
    ]
    assert list(secs[2][1].index) == ["1927"]


def test_industry_returns_decimal_and_missing():
    vw = data.industry_returns_from_text(SAMPLE, "vw")
    assert list(vw.columns) == ["Food", "Beer", "Smoke"]
    assert vw.index[0] == pd.Period("1926-07", "M")
    assert vw.loc["1926-08", "Beer"] == pytest.approx(0.2703)
    assert np.isnan(vw.loc["1926-08", "Smoke"])
    ew = data.industry_returns_from_text(SAMPLE, "ew")
    assert ew.loc["1926-07", "Smoke"] == pytest.approx(0.03)
    assert np.isnan(ew.loc["1926-09", "Smoke"])


def test_factors_takes_monthly_section_only():
    f = data.factors_from_text(FACTORS)
    assert len(f) == 2
    assert f.loc["1926-07", "RF"] == pytest.approx(0.0022)


def test_read_zip_text_roundtrip(tmp_path):
    p = tmp_path / "x.zip"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("x.csv", SAMPLE)
    assert data.read_zip_text(p) == SAMPLE
