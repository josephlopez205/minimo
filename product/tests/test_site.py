"""The figures typed into the pages and documents must match the result files."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from product.api import app
from product.economics import DEFAULTS, gb_per_month, net_value

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "product" / "web"
SITE = json.loads((WEB / "data" / "site.json").read_text())
FINAL = json.loads((ROOT / "results" / "final_metrics.json").read_text())
client = TestClient(app)


def text(path):
    """Page text without tags, on one line."""
    source = path.read_text(encoding="utf8") if isinstance(path, Path) else client.get(path).text
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", source))


def loss(d):
    return SITE["baseline"]["logreg"]["f1"] - next(r["f1"] for r in SITE["curve"]["logreg"] if r["d"] == d)


HOME, CASE, CARD = text(WEB / "index.html"), text("/business-case"), text("/model-card")


def test_site_data_comes_from_the_locked_results():
    cv = pd.read_csv(ROOT / "results" / "cv_results.csv")
    pca = cv[(cv.method == "pca") & (cv.classifier == "logreg") & (cv.seed == 0)].groupby("d").macro_f1
    for r in SITE["curve"]["logreg"]:
        assert r["f1"] == pytest.approx(pca.mean()[r["d"]]) and r["sd"] == pytest.approx(pca.std()[r["d"]])
    base = cv[(cv.method == "none") & (cv.classifier == "logreg")].macro_f1.mean()
    assert SITE["baseline"]["logreg"]["f1"] == pytest.approx(base)
    assert SITE["loss"] == pytest.approx(SITE["full"]["test_macro_f1"] - SITE["final"]["test_macro_f1"])
    flat = json.dumps(FINAL)
    for v in (SITE["final"]["test_macro_f1"], SITE["full"]["test_macro_f1"], SITE["final"]["test_accuracy"]):
        assert repr(v) in flat


def test_home_page_figures():
    small, full = SITE["final"], SITE["full"]
    assert f"{100 * (1 - 60 / 561):.0f}%" in HOME and "240 bytes instead of 2,244" in HOME
    for v in (small["test_macro_f1"], full["test_macro_f1"], min(small["f1_per_volunteer"].values())):
        assert f"{v:.3f}" in HOME
    assert f"loss was {SITE['loss']:.4f}" in HOME and f"a miss of {SITE['loss'] - .02:.4f}" in HOME
    assert f"100 values lost only {loss(100):.3f}" in HOME and f"cut data by {100 * (1 - 100 / 561):.0f}%" in HOME
    assert f"{(WEB / 'data' / 'encoder.bin').stat().st_size / 1000:.0f} kB" in HOME
    assert sum(t["met"] for t in SITE["targets"]) == 3 and len(SITE["targets"]) == 5 and "five targets and met three" in HOME
    assert SITE["verdict"] == "No-go" and "no-go for launch today" in HOME


def test_business_case_figures():
    m, h = net_value(60, loss(60)), DEFAULTS["hours_per_day"]
    assert SITE["money"]["net"] == pytest.approx(m["net"]) and SITE["defaults"] == DEFAULTS
    z = SITE["compression"]
    for words in (f"${m['saving']:.0f}", f"−${m['running_cost']:.0f}", f"−${m['error_cost']:,.0f}", f"−${-m['net']:.0f}",
                  f"{m['gb_saved_per_user']:.2f} GB per user", f"{m['extra_wrong_windows'] / 1e6:.1f} million windows",
                  f"${m['break_even_error_cost'] * 1e6:.0f} per million", f"loss of {loss(60):.3f}",
                  f"loses ${-net_value(100, loss(100))['net']:.0f} a month", f"lost {loss(100):.3f} and cut data by 82%",
                  f"{gb_per_month(561, h):.2f} GB", f"{gb_per_month(561, h) * z['raw_gzip_batch'] / z['raw_bytes']:.2f} GB",
                  f"{gb_per_month(60, h) * 1000:.0f} MB", f"{gb_per_month(.25, h) * 1e6:.0f} kB",
                  f"saves only {100 * (1 - z['raw_gzip_batch'] / z['raw_bytes']):.0f}%", f"{SITE['latency']['p95_ms']:.1f} ms"):
        assert words in CASE, words
    assert .4 < loss(100) / loss(60) < .55          # "halve the cost of mistakes"
    assert DEFAULTS["running_cost"] == pytest.approx(.0418 * 730, abs=.01)


def test_model_card_figures():
    small, full, c = SITE["final"], SITE["full"], SITE["calibration"]
    for r in (small, full):
        assert f"{r['test_macro_f1']:.3f}" in CARD and f"{r['test_accuracy']:.3f}" in CARD
        assert "{:.3f} to {:.3f}".format(*r["ci95"]) in CARD
    a, b = small["f1_per_volunteer"], full["f1_per_volunteer"]
    assert sorted(a, key=a.get)[:2] == ["10", "9"] and all(a[k] < b[k] for k in a)
    assert f"states {100 * c['mean_confidence']:.1f}%" in CARD and f"right {100 * c['accuracy']:.1f}%" in CARD
    m = small["confusion_matrix"]
    errors = {(i, j): m[i][j] for i in range(6) for j in range(6) if i != j}
    assert max(errors, key=errors.get) == (3, 4)     # sitting taken for standing
