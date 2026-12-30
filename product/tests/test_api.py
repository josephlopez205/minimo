import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from product.api import D, VERSION, app

client = TestClient(app)
GOOD = {"model_version": VERSION, "values": [0.1] * D}


def test_valid_request_has_the_specified_shape():
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    assert set(r.json()) == {"activity", "confidence", "model_version"}
    assert 1 / 6 <= r.json()["confidence"] <= 1


def test_health():
    assert client.get("/health").json() == {"status": "ok", "model_version": VERSION, "d": D}


@pytest.mark.parametrize("change, words", [
    ({"values": [0.1] * (D - 1)}, f"got {D - 1}"),
    ({"values": [0.1] * 561}, "got 561"),
    ({"values": []}, "got 0"),
    ({"values": [None] + [0.1] * (D - 1)}, "values.0"),
    ({"values": ["0.1"] * D}, "values.0"),
    ({"values": [True] * D}, "values.0"),
    ({"model_version": "9.9"}, "Unknown model_version"),
    ({"extra": 1}, "extra"),
])
def test_bad_requests_are_explained(change, words):
    r = client.post("/predict", json={**GOOD, **change})
    assert r.status_code == 422 and words in r.json()["error"]


@pytest.mark.parametrize("text", ["NaN", "Infinity", "1e999"])
def test_values_that_are_not_finite(text):
    body = json.dumps(GOOD).replace("0.1", text, 1)
    r = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422 and "values.0" in r.json()["error"]


def test_malformed_and_missing_fields():
    assert client.post("/predict", content="{", headers={"content-type": "application/json"}).status_code == 422
    assert "values" in client.post("/predict", json={"model_version": VERSION}).json()["error"]


def test_batch_agrees_with_single_requests():
    W = np.random.default_rng(1).normal(size=(5, D)).tolist()
    many = client.post("/predict/batch", json={"model_version": VERSION, "windows": W}).json()["predictions"]
    one = [client.post("/predict", json={"model_version": VERSION, "values": w}).json() for w in W]
    assert many == [{k: o[k] for k in ("activity", "confidence")} for o in one]


def test_batch_limits():
    send = lambda w: client.post("/predict/batch", json={"model_version": VERSION, "windows": w})
    assert send([[0.0] * D] * 1000).status_code == 200
    assert send([[0.0] * D] * 1001).status_code == 422
    assert send([]).status_code == 422
    assert "windows.1" in send([[0.0] * D, [0.0]]).json()["error"]
    big = client.post("/predict", content=b" " * 4_000_001, headers={"content-type": "application/json"})
    assert big.status_code == 413


def test_pages_and_unknown_paths():
    for path in ("/", "/demo", "/dashboard", "/business-case", "/model-card", "/docs"):
        r = client.get(path)
        assert r.status_code == 200 and "text/html" in r.headers["content-type"], path
        assert "content-security-policy" in r.headers
    assert client.get("/nothing").status_code == 404
    assert client.get("/static/../api.py").status_code == 404
