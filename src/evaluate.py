"""Grouped cross-validation, the selection rule and the bootstrap over volunteers."""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection

from .config import (CLASSIFIER_ORDER, METHOD_ORDER, N_SPLITS, RESULTS, RF_TREES,
                     SEED, TOLERANCE)

CV_FILE = RESULTS / "cv_results.csv"
VOLUNTEER_FILE = RESULTS / "cv_volunteers.csv"
KEYS = ["method", "d", "classifier", "seed"]


def folds(X, y, groups):
    return list(GroupKFold(n_splits=N_SPLITS).split(X, y, groups))


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro")


def make_pipeline(method, d, classifier, seed=0):
    steps = []
    if method.endswith("+std"):
        steps.append(("scale", StandardScaler()))
    base = method.removesuffix("+std")
    if base == "pca":
        # The exact solver Scikit-Learn's "auto" picks for this shape (see Part D).
        steps.append(("reduce", PCA(d, svd_solver="covariance_eigh")))
    elif base == "gaussian_rp":
        steps.append(("reduce", GaussianRandomProjection(d, random_state=seed)))
    elif base == "sparse_rp":
        steps.append(("reduce", SparseRandomProjection(d, random_state=seed,
                                                       dense_output=True)))
    elif base != "none":
        raise ValueError(method)
    if classifier == "logreg":
        clf = LogisticRegression(C=1.0, max_iter=3000)
    else:
        clf = RandomForestClassifier(RF_TREES, random_state=SEED, n_jobs=-1)
    return Pipeline(steps + [("classify", clf)])


def cross_validate(X, y, groups, method, d, classifier, seed=0):
    """One configuration over all folds. Every step is fitted on training folds only."""
    rows, people = [], []
    key = dict(method=method, d=d, classifier=classifier, seed=seed)
    for k, (tr, va) in enumerate(folds(X, y, groups)):
        assert set(groups[tr]).isdisjoint(groups[va])
        Xtr, Xva = X[tr], X[va]
        pipe = make_pipeline(method, d, classifier, seed)
        t = time.perf_counter()
        pipe.fit(Xtr, y[tr])
        fit_time = time.perf_counter() - t
        t = time.perf_counter()
        pred = pipe.predict(Xva)
        predict_time = time.perf_counter() - t
        reduce_time = 0.0
        if len(pipe.steps) > 1:            # time the reduction steps alone
            reducer = clone(pipe[:-1])
            t = time.perf_counter()
            reducer.fit(Xtr)
            reduce_time = time.perf_counter() - t
        rows.append({**key, "fold": k, "macro_f1": macro_f1(y[va], pred),
                     "fit_time_s": fit_time, "reduce_fit_time_s": reduce_time,
                     "predict_time_s": predict_time})
        for s in np.unique(groups[va]):
            i = groups[va] == s
            people.append({**key, "volunteer": s, "macro_f1": macro_f1(y[va][i], pred[i])})
    return rows, people


def run_grid(X, y, groups, configs):
    """Run configurations not yet in cv_results.csv, saving after each one."""
    done = set()
    if CV_FILE.exists():
        done = set(pd.read_csv(CV_FILE)[KEYS].itertuples(index=False, name=None))
    for config in configs:
        if tuple(config) in done:
            continue
        rows, people = cross_validate(X, y, groups, *config)
        # The CV file is written last, because it marks the configuration as done.
        for path, new in ((VOLUNTEER_FILE, people), (CV_FILE, rows)):
            pd.DataFrame(new).to_csv(path, mode="a", header=not path.exists(), index=False)
        print(config, f"F1 {np.mean([r['macro_f1'] for r in rows]):.4f}", flush=True)
    return pd.read_csv(CV_FILE)


def summarize(cv):
    """Mean over folds per seed, then mean over seeds; sd is the spread across folds."""
    by_fold = cv.groupby(["method", "d", "classifier", "fold"], as_index=False).mean()
    return (by_fold.groupby(["method", "d", "classifier"])
            .agg(f1=("macro_f1", "mean"), sd=("macro_f1", "std"),
                 fit_s=("fit_time_s", "mean"), reduce_s=("reduce_fit_time_s", "mean"),
                 predict_s=("predict_time_s", "mean")).reset_index())


def select(summary):
    """The rule from config.py. Returns (chosen row, reference baseline row)."""
    base = summary[summary.method == "none"]
    reference = base.loc[base.f1.idxmax()]
    ok = summary[summary.method.isin(METHOD_ORDER)
                 & (summary.f1 >= reference.f1 - TOLERANCE)].copy()
    if ok.empty:
        raise ValueError("No reduced pipeline is within the tolerance")
    ok["m"] = ok.method.map(METHOD_ORDER.index)
    ok["c"] = ok.classifier.map(CLASSIFIER_ORDER.index)
    return ok.sort_values(["d", "m", "c"]).iloc[0], reference


def smallest_d(summary, method, classifier):
    """Smallest d within TOLERANCE of the same classifier's 561-feature baseline."""
    s = summary[summary.classifier == classifier]
    base = s[s.method == "none"].f1.iloc[0]
    ok = s[(s.method == method) & (s.f1 >= base - TOLERANCE)]
    return None if ok.empty else int(ok.d.min())


def bootstrap_volunteers(y, groups, predictions, n=2000, seed=SEED):
    """Resample whole volunteers. Returns macro-F1 draws, one column per model."""
    rng = np.random.default_rng(seed)
    people = np.unique(groups)
    index = {s: np.flatnonzero(groups == s) for s in people}
    draws = np.empty((n, len(predictions)))
    for b in range(n):
        i = np.concatenate([index[s] for s in rng.choice(people, len(people))])
        draws[b] = [macro_f1(y[i], p[i]) for p in predictions]
    return draws
