"""Download the UCI HAR dataset [Anguita et al., 2013] into data/UCI HAR Dataset/.

Usage:  python unduh_ucihar.py
The dataset is not redistributed in this repository; it is fetched from the UCI Machine Learning Repository
(CC BY 4.0). If the download is blocked, download the zip manually from the URL below and run:
        python unduh_ucihar.py --zip path/to/downloaded.zip
"""
import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
TARGET = Path(__file__).resolve().parent / "data"
CHECK = TARGET / "UCI HAR Dataset" / "train" / "X_train.txt"


def extract(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        inner = [n for n in z.namelist() if n.endswith("UCI HAR Dataset.zip")]
        if inner:  # the UCI archive wraps the dataset in a second zip
            return extract(z.read(inner[0]))
        z.extractall(TARGET)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="use an already downloaded zip instead of downloading")
    a = ap.parse_args()
    if CHECK.exists():
        print(f"Dataset already present: {CHECK.parent.parent}")
        return
    TARGET.mkdir(exist_ok=True)
    if a.zip:
        blob = Path(a.zip).read_bytes()
    else:
        print(f"Downloading {URL}")
        with urllib.request.urlopen(URL) as r:
            blob = r.read()
    extract(blob)
    if not CHECK.exists():
        sys.exit(f"Extraction finished but {CHECK} was not found; please check the zip contents.")
    print(f"Done: {CHECK.parent.parent}")


if __name__ == "__main__":
    main()
