"""Download the homelessness tables from the pinned upstream GIFF commit into data/raw and verify their SHA-256.

    python scripts/download_data.py                    # from GitHub
    python scripts/download_data.py --source <folder>  # copy from a local checkout of the GIFF repository data folder
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from sfi.data import data_dir, download


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=None, help="local folder holding BARTprobs.csv, homelessData.csv")
    ap.add_argument("--dest", type=Path, default=None, help="target folder (default: data/raw or $SFI_DATA_DIR)")
    a = ap.parse_args()
    download(a.dest, a.source)
    print(f"verified data in {a.dest or data_dir()}")


if __name__ == "__main__":
    main()
