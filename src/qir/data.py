"""Download and parse data from the Kenneth R. French Data Library.

All return series are converted from percent to decimal. Monthly rows are indexed
by a pandas ``PeriodIndex`` (freq ``M``) so a row labelled ``1990-01`` holds the
return realised over January 1990.

Data limitations (see README for discussion):
* The library is revised whenever CRSP is updated, so a series downloaded today
  is not the series an investor saw historically (not point-in-time). We record
  the CRSP vintage and a SHA-256 hash of every file in ``data/MANIFEST.json``.
* Industry portfolios are constructed by French from all CRSP common stocks
  (including firms that later delisted), which removes most survivorship bias at
  the portfolio level, but the industry taxonomy itself is a modern construct.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

KF_BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"

DATASETS: Dict[str, str] = {
    "ind10": "10_Industry_Portfolios_CSV.zip",
    "ind30": "30_Industry_Portfolios_CSV.zip",
    "ind49": "49_Industry_Portfolios_CSV.zip",
    "ff3": "F-F_Research_Data_Factors_CSV.zip",
    "mom": "F-F_Momentum_Factor_CSV.zip",
}

MISSING_SENTINELS = (-99.99, -999.0)
_DATA_ROW = re.compile(r"^\s*(\d{4}|\d{6})\s*,")
_VINTAGE = re.compile(r"using the (\d{6}) CRSP database")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, raw_dir: Path, force: bool = False, timeout: int = 60) -> Path:
    """Download one dataset zip into ``raw_dir`` and update the manifest."""
    import requests  # imported lazily so offline use/tests do not need it

    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / DATASETS[name]
    if path.exists() and not force:
        return path
    url = KF_BASE_URL + DATASETS[name]
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "qir-research/0.1"})
    resp.raise_for_status()
    path.write_bytes(resp.content)
    _update_manifest(raw_dir.parent / "MANIFEST.json", name, url, path)
    return path


def _update_manifest(manifest_path: Path, name: str, url: str, path: Path) -> None:
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    text = read_zip_text(path)
    m = _VINTAGE.search(text)
    manifest[name] = {
        "file": path.name,
        "url": url,
        "sha256": _sha256(path),
        "crsp_vintage": m.group(1) if m else None,
        "downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def read_zip_text(path: Path) -> str:
    """Return the text of the single CSV contained in a Ken French zip file."""
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected one CSV in {path}, found {names}")
        raw = zf.read(names[0])
    return raw.decode("latin-1")


def parse_sections(text: str) -> List[Tuple[str, pd.DataFrame]]:
    """Split a Ken French CSV into ``(title, DataFrame)`` sections.

    A section is a header line beginning with ``,`` followed by contiguous rows
    whose first field is a 4-digit (annual) or 6-digit (monthly) date. The title
    is the closest preceding non-blank, non-data line (empty string if none).
    Values are returned as raw floats (percent), with missing sentinels -> NaN.
    """
    lines = text.splitlines()
    sections: List[Tuple[str, pd.DataFrame]] = []
    i = 0
    last_text = ""
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith(","):
            columns = [c.strip() for c in stripped.split(",")[1:]]
            rows, dates = [], []
            j = i + 1
            while j < len(lines) and _DATA_ROW.match(lines[j]):
                parts = [p.strip() for p in lines[j].split(",")]
                dates.append(parts[0])
                rows.append([float(p) if p else np.nan for p in parts[1 : len(columns) + 1]])
                j += 1
            df = pd.DataFrame(rows, index=dates, columns=columns)
            df = df.replace(list(MISSING_SENTINELS), np.nan)
            sections.append((last_text, df))
            i = j
            continue
        if stripped and not _DATA_ROW.match(line):
            last_text = stripped
        i += 1
    return sections


def _monthly(df: pd.DataFrame) -> pd.DataFrame:
    if not all(len(d) == 6 for d in df.index):
        raise ValueError("section is not monthly")
    out = df.astype(float) / 100.0
    out.index = pd.PeriodIndex([f"{d[:4]}-{d[4:]}" for d in df.index], freq="M")
    out.index.name = "month"
    return out


def industry_returns_from_text(text: str, weighting: str = "vw") -> pd.DataFrame:
    """Monthly industry returns (decimal) from the text of an industry CSV."""
    key = {"vw": "value weighted returns -- monthly", "ew": "equal weighted returns -- monthly"}[weighting]
    for title, df in parse_sections(text):
        if key in title.lower():
            return _monthly(df)
    raise ValueError(f"section {key!r} not found")


def factors_from_text(text: str) -> pd.DataFrame:
    """First monthly section of a factor CSV (e.g. Mkt-RF, SMB, HML, RF)."""
    for _, df in parse_sections(text):
        if len(df) and all(len(d) == 6 for d in df.index):
            return _monthly(df)
    raise ValueError("no monthly section found")


def load_industries(n: int, weighting: str = "vw", raw_dir: Path = Path("data/raw")) -> pd.DataFrame:
    path = Path(raw_dir) / DATASETS[f"ind{n}"]
    return industry_returns_from_text(read_zip_text(path), weighting)


def load_factors(raw_dir: Path = Path("data/raw")) -> pd.DataFrame:
    """Fama-French 3 factors + RF joined with the UMD momentum factor (decimal)."""
    ff3 = factors_from_text(read_zip_text(Path(raw_dir) / DATASETS["ff3"]))
    mom = factors_from_text(read_zip_text(Path(raw_dir) / DATASETS["mom"]))
    mom.columns = ["UMD"]
    return ff3.join(mom, how="left")


def ensure_all(raw_dir: Path = Path("data/raw"), force: bool = False) -> Dict[str, Path]:
    return {name: download(name, raw_dir, force=force) for name in DATASETS}
