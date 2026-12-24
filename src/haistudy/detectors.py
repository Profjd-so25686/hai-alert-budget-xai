"""Detectors: windowed PCA, isolation forest and autoencoder.

Every detector has the same interface, so tuning, calibration and explanation
treat them alike:

    fit(X)        learn from scaled TRAINING windows (normal operation only)
    score(X)      one anomaly score per window, higher = more anomalous
    complexity    simpler = smaller; used only if recall and AUPRC both tie
    settings()    the hyperparameters, for the results record

X is always the scaled feature matrix (``windows.apply_scaler``) as a numpy
array, 395 columns in the study.

The autoencoder is in autoencoder.py, so that PCA and the forest do not need
PyTorch to be loaded.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from .explain import mean_path_length


class PCADetector:
    """Windowed PCA: score = squared reconstruction error.

    PCA keeps the fewest components that explain at least ``variance`` of the
    variance in the training windows. A window that the retained components
    cannot reconstruct well lies off the normal subspace and scores high.

    ``svd_solver="full"`` makes the fit exact and deterministic, so the five
    model seeds give identical PCA models; the seeds matter only for the
    isolation forest and the autoencoder.
    """

    name = "pca"

    def __init__(self, variance: float):
        if not 0 < variance < 1:
            raise ValueError("variance must be a fraction between 0 and 1")
        self.variance = variance
        self.pca = None

    def fit(self, X: np.ndarray) -> "PCADetector":
        self.pca = PCA(n_components=self.variance, svd_solver="full").fit(np.asarray(X, dtype=float))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.pca is None:
            raise RuntimeError("fit the detector first")
        X = np.asarray(X, dtype=float)
        recon = self.pca.inverse_transform(self.pca.transform(X))
        return ((X - recon) ** 2).sum(axis=1)

    @property
    def n_components(self) -> int:
        return int(self.pca.n_components_)

    @property
    def complexity(self) -> int:
        return self.n_components

    def settings(self) -> dict:
        out = {"variance_retained": self.variance}
        if self.pca is not None:
            out["n_components"] = self.n_components
            out["variance_explained"] = float(self.pca.explained_variance_ratio_.sum())
        return out


class IsolationForestDetector:
    """Isolation forest: score = negative mean path length.

    Each tree splits a random sample of training windows at random until they
    are separated. Unusual windows are separated in few splits, so a short
    mean path means anomalous; the sign is flipped so that higher = more
    anomalous. The mean path length is also the output that TreeSHAP and
    KernelSHAP explain, so detection and explanation use the same number.

    ``seed`` fixes both the samples and the splits. ``n_jobs`` affects speed only.
    """

    name = "isolation_forest"

    def __init__(self, n_estimators: int, max_samples: int, seed: int, n_jobs: int = -1):
        self.n_estimators = int(n_estimators)
        self.max_samples = int(max_samples)
        self.seed = int(seed)
        self.n_jobs = n_jobs
        self.forest = None

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        self.forest = IsolationForest(n_estimators=self.n_estimators, max_samples=self.max_samples,
                                      random_state=self.seed, n_jobs=self.n_jobs).fit(np.asarray(X, dtype=float))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.forest is None:
            raise RuntimeError("fit the detector first")
        return -mean_path_length(self.forest, np.asarray(X, dtype=float))

    @property
    def complexity(self) -> int:
        return self.n_estimators * self.max_samples

    def settings(self) -> dict:
        return {"n_estimators": self.n_estimators, "max_samples": self.max_samples, "seed": self.seed}