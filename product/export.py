"""Build everything the product needs from the research results.

    python -m product.export

Writes the split model, the browser encoder, the replay data and site.json. The final
model is fixed: test windows are packaged for replay and never used to choose anything.
"""
import gzip
import io
import json
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from product.economics import DEFAULTS, net_value
from src.config import DATA, MODELS, RESULTS, TOLERANCE
from src.data import ACTIVITIES, load_test, load_train
from src.evaluate import folds, make_pipeline, summarize

HERE = Path(__file__).resolve().parent
ASSETS, WEB = HERE / "assets", HERE / "web" / "data"
VERSION = "1.0"
LABELS = {1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS",
          4: "SITTING", 5: "STANDING", 6: "LAYING"}


def split_model():
    pipe = joblib.load(MODELS / "pipeline.joblib")
    pca, clf = pipe.named_steps["reduce"], pipe.named_steps["classify"]
    d = pca.n_components_
    joblib.dump({"model_version": VERSION, "d": d, "model": pca}, HERE / "encoder.joblib")
    joblib.dump({"model_version": VERSION, "d": d, "model": clf}, HERE / "classifier.joblib")
    # The server needs only the classifier; the encoder lives on the phone.
    np.savez(ASSETS / "classifier.npz", coef=clf.coef_, intercept=clf.intercept_,
             labels=np.array([LABELS[c] for c in clf.classes_]), version=VERSION)
    np.concatenate([pca.mean_, pca.components_.ravel()]).astype("<f4").tofile(WEB / "encoder.bin")
    return pipe, d


def raw_test_acceleration():
    """Total acceleration in g, every second sample: windows x 64 x 3."""
    outer = zipfile.ZipFile(DATA / "har.zip")
    inner = zipfile.ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip")))
    axes = []
    for a in "xyz":
        with inner.open(f"UCI HAR Dataset/test/Inertial Signals/total_acc_{a}_test.txt") as f:
            axes.append(pd.read_csv(f, sep=r"\s+", header=None, dtype=np.float32).to_numpy()[:, ::2])
    return np.stack(axes, axis=2)


def replay_files():
    X, y, g = load_test()
    acc = raw_test_acceleration()
    people = []
    for s in np.unique(g):
        i = g == s
        X[i].astype("<f4").tofile(WEB / f"features_{s}.bin")
        (acc[i] * 1000).round().clip(-32768, 32767).astype("<i2").tofile(WEB / f"acc_{s}.bin")
        people.append({"id": int(s), "windows": int(i.sum()), "truth": [LABELS[c] for c in y[i]]})
    (WEB / "replay.json").write_text(json.dumps(people, separators=(",", ":")))
    # Twelve windows, two per activity, from one volunteer, as an upload example.
    who = np.flatnonzero(g == people[0]["id"])
    pick = np.concatenate([who[y[who] == c][5:7] for c in ACTIVITIES])
    header = ",".join(f"f{k}" for k in range(1, 562))
    np.savetxt(WEB / "sample.csv", X[pick], delimiter=",", fmt="%.6g", header=header, comments="")


def calibration(d):
    """Out-of-fold confidence of the final configuration, training volunteers only."""
    X, y, g = load_train()
    conf, hit = np.empty(len(y)), np.empty(len(y), bool)
    for tr, va in folds(X, y, g):
        pipe = make_pipeline("pca", d, "logreg").fit(X[tr], y[tr])
        P = pipe.predict_proba(X[va])
        conf[va], hit[va] = P.max(axis=1), pipe.classes_[P.argmax(axis=1)] == y[va]
    edges = np.linspace(0, 1, 11)
    b = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, 9)
    bins = [{"low": edges[k], "high": edges[k + 1], "n": int((b == k).sum()),
             "confidence": conf[b == k].mean(), "accuracy": hit[b == k].mean()}
            for k in range(10) if (b == k).any()]
    ece = sum(q["n"] * abs(q["confidence"] - q["accuracy"]) for q in bins) / len(y)
    return {"bins": bins, "expected_calibration_error": ece,
            "mean_confidence": conf.mean(), "accuracy": hit.mean()}


def ordinary_compression(pipe):
    """gzip on training windows, for the third alternative in the business case."""
    X, _, _ = load_train()
    X = X.astype("<f4")
    Z = pipe[:-1].transform(X).astype("<f4")
    size = lambda A: len(gzip.compress(A.tobytes(), 9))
    one = np.random.default_rng(0).choice(len(X), 300, replace=False)
    return {"raw_bytes": 561 * 4, "encoded_bytes": Z.shape[1] * 4,
            "raw_gzip_single": float(np.mean([size(X[i]) for i in one])),
            "raw_gzip_batch": size(X[:1000]) / 1000,
            "encoded_gzip_batch": size(Z[:1000]) / 1000}


def site(pipe, d):
    s = summarize(pd.read_csv(RESULTS / "cv_results.csv"))
    curve = {c: s[(s.method == "pca") & (s.classifier == c)][["d", "f1", "sd"]].to_dict("records")
             for c in ("logreg", "forest")}
    base = {c: s[(s.method == "none") & (s.classifier == c)][["f1", "sd"]].iloc[0].to_dict()
            for c in ("logreg", "forest")}
    m = json.loads((RESULTS / "final_metrics.json").read_text())
    final, full = m["final"], m["baseline"]
    cv_loss = base["logreg"]["f1"] - next(r["f1"] for r in curve["logreg"] if r["d"] == d)
    latency = ASSETS / "latency.json"
    latency = json.loads(latency.read_text()) if latency.exists() else None
    worst = min(final["f1_per_volunteer"].items(), key=lambda kv: kv[1])
    loss, cut, money = -m["change_from_baseline"]["macro_f1"], 1 - d / 561, net_value(d, cv_loss)
    targets = [
        {"id": "loss", "measure": "Macro-F1 loss against 561 features", "target": "At most 0.02",
         "result": f"{loss:.4f}", "met": loss <= TOLERANCE},
        {"id": "worst", "measure": "Lowest macro-F1 for any test volunteer", "target": "At least 0.80",
         "result": f"{worst[1]:.3f} (volunteer {worst[0]})", "met": worst[1] >= .80},
        {"id": "cut", "measure": "Reduction in data sent", "target": "At least 80%",
         "result": f"{cut:.1%}", "met": cut >= .80},
        {"id": "latency", "measure": "API response time, 95th percentile, local", "target": "Under 100 ms",
         "result": f"{latency['p95_ms']:.1f} ms" if latency else "not measured",
         "met": bool(latency and latency["p95_ms"] < 100)},
        {"id": "net", "measure": "Net value under cautious assumptions", "target": "Above zero",
         "result": f"{'-' if money['net'] < 0 else ''}${abs(money['net']):,.0f} per month",
         "met": money["net"] > 0}]
    missed = sum(not t["met"] for t in targets)
    return {
        "model_version": VERSION, "d": d, "curve": curve, "baseline": base,
        "final": {k: final[k] for k in ("test_macro_f1", "test_accuracy", "ci95", "f1_per_volunteer",
                                        "confusion_matrix")},
        "full": {k: full[k] for k in ("test_macro_f1", "test_accuracy", "ci95", "f1_per_volunteer")},
        "loss": loss, "loss_ci95": sorted(-v for v in m["change_from_baseline"]["ci95"]),
        "cv_loss": cv_loss, "defaults": DEFAULTS, "money": money, "latency": latency,
        "targets": targets, "verdict": "Go" if missed == 0 else "Revise" if missed == 1 else "No-go",
        "calibration": calibration(d), "compression": ordinary_compression(pipe)}


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True); WEB.mkdir(parents=True, exist_ok=True)
    pipe, d = split_model()
    replay_files()
    out = site(pipe, d)
    (WEB / "site.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("money", "targets", "verdict", "calibration", "compression")},
                     indent=1, default=float))
