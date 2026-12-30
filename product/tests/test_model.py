"""The split model must give the same predictions as the research pipeline."""
import json

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix

from product.api import D, HERE, LABELS, classify
from src.config import MODELS, RESULTS
from src.data import load_train

WEB = HERE / "web" / "data"
B = np.fromfile(WEB / "encoder.bin", "<f4")
MEAN, COMPONENTS = B[:561], B[561:].reshape(D, 561)


def test_split_and_browser_versions_match_the_pipeline():
    X, _, _ = load_train(mmap=True)
    X = np.array(X[::5])
    pipe = joblib.load(MODELS / "pipeline.joblib")
    P, want = pipe.predict_proba(X), pipe.predict(X)
    enc, clf = joblib.load(HERE / "encoder.joblib"), joblib.load(HERE / "classifier.joblib")
    assert enc["model_version"] == clf["model_version"] and enc["d"] == clf["d"] == D
    assert (clf["model"].predict(enc["model"].transform(X)) == want).all()
    got = classify((X.astype("f4") - MEAN) @ COMPONENTS.T)      # single precision, as in the browser
    assert [q["activity"] for q in got] == [LABELS[c - 1] for c in want]
    assert np.allclose([q["confidence"] for q in got], P.max(axis=1), atol=1e-3)


def test_replay_reproduces_the_saved_confusion_matrix():
    truth, pred = [], []
    for p in json.loads((WEB / "replay.json").read_text()):
        X = np.fromfile(WEB / f"features_{p['id']}.bin", "<f4").reshape(-1, 561)
        assert len(X) == p["windows"] == len(p["truth"])
        truth += p["truth"]
        pred += [q["activity"] for q in classify((X - MEAN) @ COMPONENTS.T)]
    saved = json.loads((RESULTS / "final_metrics.json").read_text())["final"]["confusion_matrix"]
    assert confusion_matrix(truth, pred, labels=LABELS).tolist() == saved
