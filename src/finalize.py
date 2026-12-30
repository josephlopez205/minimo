"""Part H. Lock the final choice, commit it, then score the test set once.

    python -m src.finalize lock     # applies the rule in config.py to the CV results
    git add results/final_choice.json && git commit
    python -m src.finalize test     # refuses to run without that commit, or twice
"""
import json
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .config import MODELS, RESULTS, ROOT, TOLERANCE
from .data import load_test, load_train
from .evaluate import (CV_FILE, bootstrap_volunteers, macro_f1, make_pipeline, select,
                       summarize)

CHOICE, METRICS = RESULTS / "final_choice.json", RESULTS / "final_metrics.json"


def lock():
    if METRICS.exists():
        sys.exit("The test set has already been used; the choice cannot change now.")
    row, ref = select(summarize(pd.read_csv(CV_FILE)))
    choice = {"method": row.method, "d": int(row.d), "classifier": row.classifier, "seed": 0,
              "cv_macro_f1": row.f1, "cv_fold_sd": row.sd,
              "baseline_classifier": ref.classifier, "baseline_cv_macro_f1": ref.f1,
              "baseline_cv_fold_sd": ref.sd,
              "rule": f"smallest d with mean CV macro-F1 within {TOLERANCE} of the best "
                      "561-feature baseline; ties go to the simpler method"}
    CHOICE.write_text(json.dumps(choice, indent=1))
    print(CHOICE.read_text())


def committed(path):
    git = ["git", "-C", str(ROOT)]
    name = path.relative_to(ROOT).as_posix()
    tracked = subprocess.run([*git, "ls-files", "--error-unmatch", name],
                             capture_output=True).returncode == 0
    return tracked and subprocess.run([*git, "diff", "--quiet", "HEAD", "--", name]
                                      ).returncode == 0


def stored_values(pipe):
    """Fitted numbers needed to predict: projection, mean, and classifier weights."""
    clf = pipe[-1]
    n = (clf.coef_.size + clf.intercept_.size if hasattr(clf, "coef_")
         else sum(t.tree_.node_count for t in clf.estimators_))
    for step in pipe[:-1]:
        c = step.components_
        n += (c.nnz if hasattr(c, "nnz") else c.size) + getattr(step, "mean_", np.empty(0)).size
    return int(n)


def test():
    if METRICS.exists():
        sys.exit("The test set has already been used once. See results/final_metrics.json.")
    if not committed(CHOICE):
        sys.exit("Commit results/final_choice.json first.")
    choice = json.loads(CHOICE.read_text())
    X, y, _ = load_train()
    Xt, yt, gt = load_test()
    out, preds = {"choice": choice}, []
    specs = {"final": (choice["method"], choice["d"], choice["classifier"]),
             "baseline": ("none", 561, choice["baseline_classifier"])}
    MODELS.mkdir(exist_ok=True)
    for name, (method, d, clf) in specs.items():
        pipe = make_pipeline(method, d, clf, choice["seed"]).fit(X, y)
        pred = pipe.predict(Xt)
        preds.append(pred)
        batch, single = [], []
        for _ in range(20):
            t = time.perf_counter(); pipe.predict(Xt); batch.append(time.perf_counter() - t)
        for i in range(200):
            t = time.perf_counter(); pipe.predict(Xt[i:i + 1]); single.append(time.perf_counter() - t)
        file = MODELS / ("pipeline.joblib" if name == "final" else "baseline.joblib")
        joblib.dump(pipe, file)
        out[name] = {
            "method": method, "d": d, "classifier": clf, "test_macro_f1": macro_f1(yt, pred),
            "test_accuracy": float((pred == yt).mean()),
            "f1_per_volunteer": {int(s): macro_f1(yt[gt == s], pred[gt == s]) for s in np.unique(gt)},
            "confusion_matrix": confusion_matrix(yt, pred).tolist(),
            "predict_ms_all_2947": float(np.median(batch) * 1000),
            "predict_ms_one_window": float(np.median(single) * 1000),
            "model_file_kB": file.stat().st_size / 1000, "model_stored_values": stored_values(pipe),
            "values_per_window": d}
    draws = bootstrap_volunteers(yt, gt, preds)
    ci = lambda v: np.quantile(v, [.025, .975]).tolist()
    out["final"]["ci95"], out["baseline"]["ci95"] = ci(draws[:, 0]), ci(draws[:, 1])
    out["change_from_baseline"] = {
        "macro_f1": out["final"]["test_macro_f1"] - out["baseline"]["test_macro_f1"],
        "ci95": ci(draws[:, 0] - draws[:, 1]),
        "share_of_draws_within_tolerance": float((draws[:, 0] - draws[:, 1] >= -TOLERANCE).mean())}
    METRICS.write_text(json.dumps(out, indent=1))
    print(METRICS.read_text())


if __name__ == "__main__":
    {"lock": lock, "test": test}[sys.argv[1]]()
