"""! A manually specified Bayesian network over 12 discrete shape features.

Y is a parent of every feature. Additional edges follow each vertical grid
column and connect aspect ratio to the two reflection similarities.
"""

import numpy as np


FEATURE_NAMES = (
    "TL", "TC", "TR", "ML", "MC", "MR", "BL", "BC", "BR",
    "Aspect", "LR", "TB",
)
#! Each entry is the additional feature parent; Y is always a parent.
# This order is topological and was chosen by hand, without structure learning.
FEATURE_PARENTS = (None, None, None, 0, 1, 2, 3, 4, 5, None, 9, 9)
DENSITY_CUTS = np.array([0.10, 0.25, 0.40, 0.60])
ASPECT_CUTS = np.array([0.35, 0.55, 0.75, 1.00])
SIMILARITY_CUTS = np.array([0.50, 0.65, 0.75, 0.85])
N_STATES = 5


def _images(X):
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != 784:
        raise ValueError("X must have shape (n_samples, 784)")
    if not np.issubdtype(X.dtype, np.number) or np.iscomplexobj(X):
        raise ValueError("X must contain real pixel values")
    if not np.isfinite(X).all() or np.any(X < 0) or np.any(X > 255):
        raise ValueError("Pixels must be finite and in [0, 255]")
    return (X > 128).reshape(-1, 28, 28)


def extract_features(X):
    """Return twelve fixed, five-state features from (n_samples, 784) pixels.

    Crop to the foreground bounding box, split it into a 3 by 3 grid, and
    measure foreground fractions, width/height, and reflection similarities.
    The thresholds are fixed constants, so extraction never fits on test data.
    """
    images = _images(X)
    features = np.zeros((len(images), len(FEATURE_NAMES)), dtype=np.int64)
    for index, image in enumerate(images):
        rows = np.flatnonzero(image.any(axis=1))
        columns = np.flatnonzero(image.any(axis=0))
        if not len(rows):
            # A blank has no density or width, and agrees with both reflections.
            features[index, 10:] = 4
            continue
        crop = image[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
        height, width = crop.shape
        row_edges = np.arange(4) * height // 3
        column_edges = np.arange(4) * width // 3
        for r in range(3):
            for c in range(3):
                region = crop[row_edges[r]:row_edges[r + 1],
                              column_edges[c]:column_edges[c + 1]]
                density = region.mean() if region.size else 0.0
                features[index, 3 * r + c] = np.searchsorted(
                    DENSITY_CUTS, density, side="right"
                )
        features[index, 9] = np.searchsorted(ASPECT_CUTS, width / height, side="right")
        similarities = (
            np.mean(crop == crop[:, ::-1]),
            np.mean(crop == crop[::-1, :]),
        )
        features[index, 10:] = np.searchsorted(
            SIMILARITY_CUTS, similarities, side="right"
        )
    return features


class BayesNetClassifier:
    """Learn smoothed CPTs for the fixed DAG using fully observed counts."""

    def __init__(self, alpha: float = 1.0):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        self.alpha = float(alpha)

    def fit(self, X, y):
        features = extract_features(X)
        y = np.asarray(y)
        if y.shape != (len(features),) or not len(y):
            raise ValueError("y must contain one label per image; training must be nonempty")
        if not np.isin(y, np.arange(10)).all():
            raise ValueError("Labels must be integers from 0 to 9")
        y = y.astype(np.int64)
        self.classes_ = np.arange(10)
        self.class_count_ = np.bincount(y, minlength=10)
        self.class_log_prior_ = np.log(
            (self.class_count_ + self.alpha) / (len(y) + 10 * self.alpha)
        )
        self.cpts_ = []
        self.log_cpts_ = []
        for child, parent in enumerate(FEATURE_PARENTS):
            shape = (10, N_STATES) if parent is None else (10, N_STATES, N_STATES)
            counts = np.zeros(shape, dtype=np.int64)
            indices = ((y, features[:, child]) if parent is None else
                       (y, features[:, parent], features[:, child]))
            np.add.at(counts, indices, 1)
            cpt = (counts + self.alpha) / (
                counts.sum(axis=-1, keepdims=True) + N_STATES * self.alpha
            )
            self.cpts_.append(cpt)
            self.log_cpts_.append(np.log(cpt))
        return self

    def _log_joint(self, X):
        if not hasattr(self, "log_cpts_"):
            raise RuntimeError("Call fit before prediction")
        features = extract_features(X)
        scores = np.broadcast_to(self.class_log_prior_, (len(features), 10)).copy()
        for child, parent in enumerate(FEATURE_PARENTS):
            table = self.log_cpts_[child]
            if parent is None:
                scores += table[:, features[:, child]].T
            else:
                scores += table[:, features[:, parent], features[:, child]].T
        return scores

    def predict(self, X):
        scores = self._log_joint(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X):
        scores = self._log_joint(X)
        scores -= scores.max(axis=1, keepdims=True)
        probabilities = np.exp(scores)
        return probabilities / probabilities.sum(axis=1, keepdims=True)
