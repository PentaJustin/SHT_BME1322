#! Bernoulli Naive Bayes for raw, flattened MNIST images.



import numpy as np


def _images(X):
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != 784:
        raise ValueError("X must have shape (n_samples, 784)")
    if not np.issubdtype(X.dtype, np.number) or np.iscomplexobj(X):
        raise ValueError("X must contain real pixel values")
    if not np.isfinite(X).all() or np.any(X < 0) or np.any(X > 255):
        raise ValueError("Pixels must be finite and in [0, 255]")
    return X > 128


class NaiveBayesClassifier:
    """Estimate a class prior and 784 Bernoulli likelihoods per class."""

    def __init__(self, alpha: float = 1.0):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        self.alpha = float(alpha)

    def fit(self, X, y):
        pixels = _images(X)
        y = np.asarray(y)
        if y.shape != (len(pixels),) or not len(y):
            raise ValueError("y must contain one label per image; training must be nonempty")
        if not np.isin(y, np.arange(10)).all():
            raise ValueError("Labels must be integers from 0 to 9")
        y = y.astype(np.int64)
        self.classes_ = np.arange(10)
        self.class_count_ = np.bincount(y, minlength=10)
        self.class_log_prior_ = np.log(
            (self.class_count_ + self.alpha) / (len(y) + 10 * self.alpha)
        )
        self.feature_count_ = np.stack([
            pixels[y == label].sum(axis=0) for label in self.classes_
        ])
        self.feature_prob_ = (self.feature_count_ + self.alpha) / (
            self.class_count_[:, None] + 2 * self.alpha
        )
        self.feature_log_prob_ = np.log(self.feature_prob_)
        self.feature_log_complement_ = np.log1p(-self.feature_prob_)
        # Sum log(1-p) once, then add log(p/(1-p)) at foreground pixels.
        self._weights = (self.feature_log_prob_ - self.feature_log_complement_).T
        self._bias = self.class_log_prior_ + self.feature_log_complement_.sum(axis=1)
        return self

    def _log_joint(self, X):
        if not hasattr(self, "_weights"):
            raise RuntimeError("Call fit before prediction")
        return _images(X).astype(np.float64) @ self._weights + self._bias

    def predict(self, X):
        scores = self._log_joint(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X):
        scores = self._log_joint(X)
        scores -= scores.max(axis=1, keepdims=True)
        probabilities = np.exp(scores)
        return probabilities / probabilities.sum(axis=1, keepdims=True)
