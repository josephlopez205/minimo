import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.config import D_GRID, METHOD_ORDER
from src.data import load_train
from src.evaluate import folds, make_pipeline, select, smallest_d
from src.pca import SVDPCA, align_signs


def test_folds_never_share_a_volunteer():
    X, y, g = load_train(mmap=True)
    seen = []
    for tr, va in folds(X, y, g):
        assert set(g[tr]).isdisjoint(g[va])
        seen += sorted(set(g[va]))
    assert sorted(seen) == sorted(set(g))      # each volunteer validated exactly once


def test_svd_pca_matches_sklearn_and_error_identity():
    X = np.random.default_rng(0).normal(size=(200, 12)) @ np.diag(np.arange(1, 13))
    mine, ref = SVDPCA(5).fit(X), PCA(5, svd_solver="full").fit(X)
    assert np.allclose(align_signs(mine.components_, ref.components_), ref.components_)
    assert np.allclose(mine.explained_variance_ratio_, ref.explained_variance_ratio_)
    err = ((X - mine.inverse_transform(mine.transform(X))) ** 2).sum() / 199
    assert np.isclose(err, mine.all_eigenvalues_[5:].sum())


def test_reduction_is_fitted_inside_the_pipeline():
    for method in METHOD_ORDER:
        assert [n for n, _ in make_pipeline(method, 5, "logreg").steps] == ["reduce", "classify"]
    assert max(D_GRID) < 561


def test_selection_rule():
    s = pd.DataFrame([("none", 561, "logreg", .93), ("none", 561, "forest", .90),
                      ("pca", 20, "logreg", .90), ("pca", 50, "logreg", .915),
                      ("gaussian_rp", 50, "logreg", .92), ("pca", 100, "logreg", .93),
                      ("pca", 20, "forest", .89), ("pca+std", 10, "logreg", .99)],
                     columns=["method", "d", "classifier", "f1"])
    row, ref = select(s)
    assert (row.method, row.d, row.classifier, ref.classifier) == ("pca", 50, "logreg", "logreg")
    assert smallest_d(s, "pca", "forest") == 20
    assert smallest_d(s, "sparse_rp", "forest") is None
