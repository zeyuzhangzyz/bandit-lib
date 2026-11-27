#!/usr/bin/env python3
"""Download the raw recommendation datasets from their official sources.

The files are placed in the layout that ``prepare_recommendation_snapshots.py``
and the loaders in ``bandit_lib.data`` expect::

    data/raw/
      ml-32m/ratings.csv                      MovieLens 32M
      lastfm/user_artists.dat                 Last.fm HetRec 2011
      amazon_reviews_2023/<Category>.jsonl.gz Amazon Reviews 2023
      KuaiRec/data/{small,big}_matrix.csv     KuaiRec
      yelp/yelp_academic_dataset_review.json  Yelp Open Dataset (manual)

Each dataset has its own license or terms of use; read them before downloading
(see docs/DATA.md). Yelp requires accepting its terms on the Yelp website, so this
script only prints where to put the file. Processed data are never committed to
this repository.

Usage::

    python scripts/download_raw_datasets.py --datasets movielens lastfm
    python scripts/download_raw_datasets.py --datasets amazon --amazon-category All_Beauty
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"
LASTFM_URL = "https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip"
AMAZON_URL = (
    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/"
    "review_categories/{category}.jsonl.gz"
)
KUAIREC_URL = "https://zenodo.org/records/18164998/files/KuaiRec.zip"

TERMS = {
    "movielens": "https://files.grouplens.org/datasets/movielens/ml-32m-README.html",
    "lastfm": "https://grouplens.org/datasets/hetrec-2011/",
    "amazon": "https://amazon-reviews-2023.github.io/",
    "kuairec": "https://github.com/chongminggao/KuaiRec (CC BY-SA 4.0)",
    "yelp": "https://business.yelp.com/data/resources/open-dataset/",
}

DATASETS = ("movielens", "lastfm", "amazon", "kuairec", "yelp")


def _download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        print(f"  exists, skipped: {destination}")
        return destination
    partial = destination.with_suffix(destination.suffix + ".part")
    print(f"  downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "bandit-lib-downloader"})
    with urllib.request.urlopen(request) as response, open(partial, "wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)
    partial.rename(destination)
    print(f"  saved {destination}")
    return destination


def _extract(archive: Path, target: Path) -> None:
    print(f"  extracting {archive.name} -> {target}")
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)


def get_movielens(raw: Path) -> None:
    if (raw / "ml-32m" / "ratings.csv").exists():
        print("  MovieLens 32M already present")
        return
    archive = _download(MOVIELENS_URL, raw / "downloads" / "ml-32m.zip")
    _extract(archive, raw)  # the archive contains the folder ml-32m/


def get_lastfm(raw: Path) -> None:
    if (raw / "lastfm" / "user_artists.dat").exists():
        print("  Last.fm already present")
        return
    archive = _download(LASTFM_URL, raw / "downloads" / "hetrec2011-lastfm-2k.zip")
    _extract(archive, raw / "lastfm")


def get_amazon(raw: Path, category: str) -> None:
    _download(
        AMAZON_URL.format(category=category),
        raw / "amazon_reviews_2023" / f"{category}.jsonl.gz",
    )


def get_kuairec(raw: Path) -> None:
    if (raw / "KuaiRec" / "data" / "small_matrix.csv").exists():
        print("  KuaiRec already present")
        return
    archive = raw / "KuaiRec.zip"
    try:
        _download(KUAIREC_URL, archive)
    except Exception as exc:  # Zenodo sometimes refuses scripted downloads
        print(f"  automatic download failed ({exc}).")
        print(f"  Download KuaiRec.zip manually from {KUAIREC_URL}")
        print(f"  and place it at {archive}; the loaders read the ZIP directly.")
        return
    _extract(archive, raw)


def explain_yelp(raw: Path) -> None:
    target = raw / "yelp" / "yelp_academic_dataset_review.json"
    if target.exists():
        print("  Yelp already present")
        return
    print("  Yelp requires accepting its terms of use; it cannot be downloaded by script.")
    print(f"  1. Download the JSON dataset from {TERMS['yelp']}")
    print(f"  2. Place yelp_academic_dataset_review.json at {target}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["movielens", "lastfm"])
    parser.add_argument("--amazon-category", default="All_Beauty")
    args = parser.parse_args(argv)

    raw = args.raw_root
    for name in args.datasets:
        print(f"[{name}] terms of use: {TERMS[name]}")
        if name == "movielens":
            get_movielens(raw)
        elif name == "lastfm":
            get_lastfm(raw)
        elif name == "amazon":
            get_amazon(raw, args.amazon_category)
        elif name == "kuairec":
            get_kuairec(raw)
        elif name == "yelp":
            explain_yelp(raw)
    return 0


if __name__ == "__main__":
    sys.exit(main())
