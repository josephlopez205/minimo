"""PCA from the singular value decomposition. Scikit-Learn is not used here."""
import numpy as np


class SVDPCA:
    def __init__(self, d):
        self.d = d

    def fit(self, X):
        m = X.shape[0]
        self.mean_ = X.mean(axis=0)
        # Centered X = U S Vt, so the covariance is V (S^2 / (m-1)) Vt.
        _, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        self.all_eigenvalues_ = S**2 / (m - 1)
        self.components_ = Vt[:self.d]
        self.explained_variance_ = self.all_eigenvalues_[:self.d]
        self.explained_variance_ratio_ = (self.explained_variance_
                                          / self.all_eigenvalues_.sum())
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.components_.T

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.mean_


def align_signs(A, reference):
    """Flip rows of A so that each has a positive dot product with the reference row."""
    signs = np.sign(np.sum(A * reference, axis=1, keepdims=True))
    return A * np.where(signs == 0, 1, signs)
