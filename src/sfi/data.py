"""Homelessness data: download with checksum verification, and loading into the 72-window GIFF layout.

The two tables come from the public GIFF repository (Kumar and Yeoh 2026), which redistributes the BART counterfactual
predictions of Kube, Das, and Fowler (2019). We do not re-host them; `download()` fetches them from a pinned upstream
commit and checks SHA-256 hashes of the LF-normalized files.
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

TREATMENTS = ["ES", "TH", "RRH", "Prev"]
PARTITIONS = ["Children", "DisablingCondition", "Ethnicity", "Gender", "PrimaryRace", "VeteranStatus"]

UPSTREAM_REPO = "YODA-Lab/General-Incentives-based-Framework-for-Fairness"
UPSTREAM_COMMIT = "bff4a6aadfef930015d239ef1a9907234ffd84cd"
UPSTREAM_DIR = "Code/GIFF-Homelessness/Data"
FILES = {
    "BARTprobs.csv": "23942e493118a6a80a85ad669783829a606b32503ebd05351200432b4db903cd",
    "homelessData.csv": "41de42cdbe3c877371b6fbd01e50f257f811293f444e044f3fc18eeb6e24c0ef",
}


def data_dir() -> Path:
    """Directory holding the raw tables; override with the SFI_DATA_DIR environment variable."""
    env = os.environ.get("SFI_DATA_DIR")
    return Path(env) if env else Path(__file__).resolve().parents[2] / "data" / "raw"


def sha256_lf(path: Path) -> str:
    """SHA-256 of the file with CRLF normalized to LF (git checkouts on Windows may convert line endings)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify(directory: Optional[Path] = None) -> bool:
    """True if every required file exists and matches its pinned hash."""
    d = directory or data_dir()
    ok = True
    for name, digest in FILES.items():
        p = d / name
        if not p.exists():
            logger.error("missing %s", p)
            ok = False
        elif sha256_lf(p) != digest:
            logger.error("hash mismatch for %s", p)
            ok = False
    return ok


def download(directory: Optional[Path] = None, source: Optional[Path] = None) -> None:
    """Fetch the tables from the pinned upstream commit (or copy them from a local `source` folder) and verify."""
    d = directory or data_dir()
    d.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = d / name
        if source is not None:
            shutil.copyfile(Path(source) / name, target)
        else:
            url = f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/{UPSTREAM_COMMIT}/{UPSTREAM_DIR}/{name}"
            logger.info("downloading %s", url)
            with urllib.request.urlopen(url, timeout=120) as r, open(target, "wb") as f:
                shutil.copyfileobj(r, f)
    if not verify(d):
        raise RuntimeError(f"data in {d} failed verification")


def load_data(directory: Optional[Path] = None) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    """Return (predictions, merged household table, number of windows), as in the GIFF homelessness code.

    Windows are equal-width bins of entry dates, one per ~30 days (72 windows); households are ordered by window and
    entry date.
    """
    d = directory or data_dir()
    if not verify(d):
        raise FileNotFoundError(f"homelessness data missing or corrupted in {d}; run scripts/download_data.py")
    probs = pd.read_csv(d / "BARTprobs.csv", index_col=0)
    hh = pd.read_csv(d / "homelessData.csv", index_col=0)
    hh = hh.rename(columns={"HouseholdIdentificationNumber": "HouseholdID"})
    df = pd.merge(probs, hh, on="HouseholdID", how="inner")
    df["EntryDate"] = pd.to_datetime(df["EntryDate"])
    nw = int((df["EntryDate"].max() - df["EntryDate"].min()).days / 30)
    df["TimeWindow"] = pd.cut(df["EntryDate"], bins=nw, labels=range(nw))
    df = df.sort_values(by=["TimeWindow", "EntryDate"])
    return probs, df, nw
