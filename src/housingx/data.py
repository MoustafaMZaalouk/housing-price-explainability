"""Download, verify and load the StatLib California housing data (Pace and Barry, 1997; 1990 Census block groups)."""
import hashlib
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://lib.stat.cmu.edu/datasets/houses.zip"
SHA256 = "8b18f0a01cf9c99a65174d18fa582aa31971dfe55a26ad794f3299937c3708d7"
TXT = "cadata.txt"
DATA_DIR = Path("data")
COLUMNS = ["value", "income", "age", "rooms", "bedrooms", "population", "households", "lat", "lon"]


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_data(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    if (data_dir / TXT).exists():
        return data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    zpath = data_dir / "houses.zip"
    urllib.request.urlretrieve(URL, zpath)
    got = sha256_of(zpath)
    if got != SHA256:
        zpath.unlink()
        raise RuntimeError(f"checksum mismatch: expected {SHA256}, got {got}")
    with zipfile.ZipFile(zpath) as zf:
        if zf.namelist() != [TXT]:
            raise RuntimeError(f"unexpected archive members: {zf.namelist()}")
        zf.extract(TXT, data_dir)
    return data_dir


def load_raw(data_dir=DATA_DIR):
    """Parse the numeric rows (9 columns) and skip the descriptive text in the file."""
    rows = []
    with open(Path(data_dir) / TXT, encoding="latin-1") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 9:
                try:
                    rows.append([float(x) for x in parts])
                except ValueError:
                    continue
    return pd.DataFrame(rows, columns=COLUMNS)


def add_features(raw):
    df = pd.DataFrame({"value": raw["value"]})
    df["income"] = raw["income"]
    df["age"] = raw["age"]
    df["rooms_per_household"] = raw["rooms"] / raw["households"]
    df["bedroom_ratio"] = raw["bedrooms"] / raw["rooms"]
    df["people_per_household"] = raw["population"] / raw["households"]
    df["households"] = raw["households"]
    df["lat"] = raw["lat"]
    df["lon"] = raw["lon"]
    return df


FEATURES = ["income", "age", "rooms_per_household", "bedroom_ratio", "people_per_household", "households", "lat", "lon"]


def spatial_groups(df, cell_deg=1.0):
    """Grid cell id per block group; used so that whole regions are held out together."""
    gx = np.floor((df["lon"] - df["lon"].min()) / cell_deg).astype(int)
    gy = np.floor((df["lat"] - df["lat"].min()) / cell_deg).astype(int)
    return (gx * 1000 + gy).to_numpy()
