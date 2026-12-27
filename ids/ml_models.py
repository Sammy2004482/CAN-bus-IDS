"""Layer 3: machine-learning detectors on the :mod:`ids.features` vectors.

* :func:`make_isolation_forest` and :func:`make_one_class_svm` are unsupervised
  and are fitted on normal traffic only (the realistic setting).
* :func:`make_random_forest` is supervised and needs labelled attacks; it is
  reported as an upper bound.

Every model exposes ``score(X)`` (higher = more anomalous) and a decision
``threshold`` tuned on a validation block with :func:`tune_threshold`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import OneClassSVM


def signed_log1p(X: np.ndarray) -> np.ndarray:
    """Compress heavy-tailed features so extreme values do not dominate scaling."""
    return np.sign(X) * np.log1p(np.abs(X))


def _preprocess() -> list:
    return [FunctionTransformer(signed_log1p), StandardScaler()]


def _avg_path_length(n: np.ndarray) -> np.ndarray:
    """Expected path length of an unsuccessful BST search (Liu et al. 2008)."""
    n = np.asarray(n, dtype=float)
    out = np.zeros_like(n)
    out[n == 2] = 1.0
    big = n > 2
    out[big] = 2.0 * (np.log(n[big] - 1.0) + np.euler_gamma) - 2.0 * (n[big] - 1.0) / n[big]
    return out


class CompiledIsolationForest:
    """Vectorised scorer equivalent to ``IsolationForest.score_samples``.

    sklearn walks its trees one by one in Python, costing ~10 ms per call even
    for 20 rows, which is too slow for 50 ms streaming windows. Here every
    tree is flattened into padded numpy arrays and all (sample, tree) pairs
    descend one level per step, so a window costs roughly 100 microseconds.
    """

    def __init__(self, forest: IsolationForest):
        trees = forest.estimators_
        n_trees = len(trees)
        width = max(t.tree_.node_count for t in trees)
        self.feature = np.zeros((n_trees, width), dtype=np.intp)
        self.threshold = np.full((n_trees, width), np.inf, dtype=np.float64)
        self.left = np.zeros((n_trees, width), dtype=np.intp)
        self.right = np.zeros((n_trees, width), dtype=np.intp)
        self.leaf_value = np.zeros((n_trees, width), dtype=np.float64)
        self.max_depth = 0
        for t, (tree, feats) in enumerate(zip(trees, forest.estimators_features_)):
            tr = tree.tree_
            n = tr.node_count
            is_leaf = tr.children_left == -1
            depth = np.zeros(n, dtype=np.int64)
            for node in range(n):  # parents precede children in sklearn trees
                if not is_leaf[node]:
                    depth[tr.children_left[node]] = depth[node] + 1
                    depth[tr.children_right[node]] = depth[node] + 1
            self.max_depth = max(self.max_depth, int(depth.max()))
            idx = np.arange(n)
            self.feature[t, :n] = np.where(is_leaf, 0, np.asarray(feats)[np.maximum(tr.feature, 0)])
            self.threshold[t, :n] = np.where(is_leaf, np.inf, tr.threshold)
            self.left[t, :n] = np.where(is_leaf, idx, tr.children_left)
            self.right[t, :n] = np.where(is_leaf, idx, tr.children_right)
            self.leaf_value[t, :n] = depth + _avg_path_length(tr.n_node_samples)
        self.norm = n_trees * _avg_path_length(np.array([forest._max_samples]))[0]
        self._rows = np.arange(n_trees)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Same values as ``IsolationForest.score_samples`` (higher = normal)."""
        X = np.asarray(X, dtype=np.float32)  # sklearn compares in float32
        n = len(X)
        node = np.zeros((n, len(self._rows)), dtype=np.intp)
        rows = self._rows[None, :]
        sample = np.arange(n)[:, None]
        for _ in range(self.max_depth):
            f = self.feature[rows, node]
            go_left = X[sample, f] <= self.threshold[rows, node]
            node = np.where(go_left, self.left[rows, node], self.right[rows, node])
        depth = self.leaf_value[rows, node].sum(axis=1)
        return -(2.0 ** (-depth / self.norm))


@dataclass
class ScoredModel:
    """A fitted estimator plus its anomaly-score convention and threshold."""

    name: str
    estimator: Pipeline
    supervised: bool
    threshold: float = 0.0
    meta: dict = field(default_factory=dict)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "ScoredModel":
        if self.supervised:
            if y is None:
                raise ValueError(f"{self.name} is supervised and needs labels")
            self.estimator.fit(X, y)
            # Parallel fit, but single-threaded inference: small streaming
            # batches are dominated by thread start-up otherwise.
            final = self.estimator[-1]
            if hasattr(final, "n_jobs"):
                final.n_jobs = 1
        else:
            if y is not None and np.any(y):
                raise ValueError(f"{self.name} must be trained on normal traffic only")
            self.estimator.fit(X)
        self.meta["n_train"] = int(len(X))
        self._fast = None
        return self

    def _compiled(self):
        """Vectorised scorer for Isolation Forest pipelines, else ``None``."""
        if getattr(self, "_fast", None) is None and isinstance(self.estimator[-1], IsolationForest):
            self._fast = (self.estimator[:-1], CompiledIsolationForest(self.estimator[-1]))
        return getattr(self, "_fast", None)

    def score(self, X: np.ndarray) -> np.ndarray:
        """Anomaly score, higher means more likely an attack."""
        if len(X) == 0:
            return np.zeros(0)
        if self.supervised:
            return self.estimator.predict_proba(X)[:, 1]
        fast = self._compiled()
        if fast is not None:
            pre, forest = fast
            return -forest.score_samples(pre.transform(X))
        return -self.estimator.score_samples(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) >= self.threshold

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fast, self._fast = getattr(self, "_fast", None), None
        joblib.dump(self, path)  # the compiled scorer is rebuilt on load
        self._fast = fast

    @staticmethod
    def load(path: str | Path) -> "ScoredModel":
        return joblib.load(path)


def make_isolation_forest(seed: int = 0) -> ScoredModel:
    est = make_pipeline(*_preprocess(),
                        IsolationForest(n_estimators=200, max_samples=2048, random_state=seed))
    return ScoredModel("iforest", est, supervised=False)


def make_one_class_svm(nu: float = 0.005, gamma: float = 0.001) -> ScoredModel:
    """RBF one-class SVM. A small ``gamma`` keeps the kernel from vanishing far
    from the training data, which would give every strong outlier the same
    score and make threshold tuning impossible."""
    est = make_pipeline(*_preprocess(), OneClassSVM(kernel="rbf", nu=nu, gamma=gamma))
    return ScoredModel("ocsvm", est, supervised=False)


def make_random_forest(seed: int = 0) -> ScoredModel:
    est = make_pipeline(*_preprocess(), RandomForestClassifier(
        n_estimators=150, max_depth=16, class_weight="balanced", n_jobs=-1, random_state=seed))
    return ScoredModel("rf", est, supervised=True)


def tune_threshold(scores: np.ndarray, labels: np.ndarray, max_fpr: float = 0.005) -> float:
    """Pick the threshold maximising F1 subject to FPR <= ``max_fpr``.

    In an IDS false positives are expensive (thousands of frames per second),
    so the FPR constraint takes priority over recall.
    """
    labels = labels.astype(bool)
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order]
    tp = np.cumsum(y)
    fp = np.cumsum(~y)
    # Only cut between distinct score values.
    last = np.r_[s[1:] != s[:-1], True]
    tp, fp, s = tp[last], fp[last], s[last]
    n_pos, n_neg = max(int(labels.sum()), 1), max(int((~labels).sum()), 1)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    f1[fp / n_neg > max_fpr] = -1.0
    best = int(np.argmax(f1))
    if f1[best] < 0:
        return float(s[0]) + 1e-9
    return float(s[best])
