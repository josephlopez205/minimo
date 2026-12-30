"""Download, load and check the UCI HAR data.

The training and test sets have separate loaders, so that Parts A to G never hold
the test features in memory.
"""
import io
import urllib.request
import zipfile

import numpy as np

from .config import DATA

URL = ("https://archive.ics.uci.edu/static/public/240/"
       "human+activity+recognition+using+smartphones.zip")
ACTIVITIES = {1: "Walking", 2: "Upstairs", 3: "Downstairs",
              4: "Sitting", 5: "Standing", 6: "Laying"}


def _open_zip():
    path = DATA / "har.zip"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.replace(path)
    outer = zipfile.ZipFile(path)
    inner = [n for n in outer.namelist() if n.endswith(".zip")]
    return zipfile.ZipFile(io.BytesIO(outer.read(inner[0]))) if inner else outer


def _read(z, name, dtype):
    member = next(n for n in z.namelist()
                  if n.endswith("/" + name) and "__MACOSX" not in n)
    with z.open(member) as f:
        return np.loadtxt(f, dtype=dtype)


def load_train(mmap=False):
    """X, y, volunteer. The features are cached as .npy; mmap=True returns np.memmap."""
    cache = DATA / "X_train.npy"
    z = _open_zip()
    if not cache.exists():
        np.save(cache, _read(z, "X_train.txt", np.float64))
    X = np.load(cache, mmap_mode="r" if mmap else None)
    return X, _read(z, "y_train.txt", int), _read(z, "subject_train.txt", int)


def load_test():
    """Only for the integrity checks and for Part H."""
    z = _open_zip()
    return (_read(z, "X_test.txt", np.float64), _read(z, "y_test.txt", int),
            _read(z, "subject_test.txt", int))


def feature_names():
    z = _open_zip()
    member = next(n for n in z.namelist()
                  if n.endswith("/features.txt") and "__MACOSX" not in n)
    return [line.split(" ", 1)[1] for line in z.read(member).decode().splitlines() if line]


def check_data():
    """Run the section 3 checks. Raises AssertionError on failure; returns a summary."""
    X, y, g = load_train()
    Xt, yt, gt = load_test()
    assert X.shape == (7352, 561) and Xt.shape == (2947, 561)
    assert len(y) == len(g) == 7352 and len(yt) == len(gt) == 2947
    assert len(set(g)) == 21 and len(set(gt)) == 9 and set(g).isdisjoint(gt)
    for A in (X, Xt):
        assert np.isfinite(A).all() and A.min() >= -1 and A.max() <= 1
    names = feature_names()
    assert len(names) == 561
    return {
        "train_shape": list(X.shape), "test_shape": list(Xt.shape),
        "train_volunteers": sorted(map(int, set(g))),
        "test_volunteers": sorted(map(int, set(gt))),
        "missing_values": 0,
        "feature_range": [float(min(X.min(), Xt.min())), float(max(X.max(), Xt.max()))],
        "names_total": len(names), "names_unique": len(set(names)),
        "class_counts": {ACTIVITIES[c]: [int((y == c).sum()), int((yt == c).sum())]
                         for c in ACTIVITIES},
        "windows_per_volunteer": {int(s): int((np.r_[g, gt] == s).sum())
                                  for s in sorted(set(g) | set(gt))},
    }
