"""Task B: regression, pruning paths, regularization, and coefficient checks."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor, export_text

from common import SEED, best, evaluate, model_details, pipeline, record

DEPTHS = list(range(1, 11)) + [None]
PRUNE_QUANTILES = [0.0, 0.25, 0.5, 0.65, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
RIDGE_ALPHA = [1e-6, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
LASSO_ALPHA = [0.001, 0.01, 0.1, 0.3, 1.0, 10.0]


class PathPrunedTree(RegressorMixin, BaseEstimator):
    """Choose an alpha by quantile of a pruning path learned only from fit rows.

    A global path would let test labels influence the candidate values. Sharing
    path quantiles instead preserves the fixed folds without this leakage.
    """

    def __init__(self, quantile=0.8, random_state=SEED):
        self.quantile = quantile
        self.random_state = random_state

    def fit(self, X, y):
        if not 0 <= self.quantile <= 1:
            raise ValueError("Pruning quantile must lie in [0, 1]")
        full = DecisionTreeRegressor(random_state=self.random_state)
        path = full.cost_complexity_pruning_path(X, y)
        self.ccp_alphas_ = path.ccp_alphas.copy()
        index = int(round(self.quantile * (len(path.ccp_alphas) - 1)))
        self.ccp_alpha_ = float(path.ccp_alphas[index])
        self.estimator_ = DecisionTreeRegressor(
            ccp_alpha=self.ccp_alpha_, random_state=self.random_state).fit(X, y)
        self.n_features_in_ = self.estimator_.n_features_in_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)


def tree(depth=None, quantile=None, scale=False):
    model = (DecisionTreeRegressor(max_depth=depth, random_state=SEED)
             if quantile is None else PathPrunedTree(quantile))
    return pipeline(model, scale)


def ridge(alpha=1.0, degree=1):
    return pipeline(Ridge(alpha=alpha), True, degree)


def run(data):
    depth_scan = [record({"depth": d}, evaluate(tree(d), data.X, data.num, data.cv, "regression"))
                  for d in DEPTHS]
    prune_scan = [record({"quantile": q}, evaluate(tree(quantile=q), data.X, data.num,
                                                  data.cv, "regression"))
                  for q in PRUNE_QUANTILES]
    ridge_scan = [record({"alpha": a}, evaluate(ridge(a), data.X, data.num, data.cv, "regression"))
                  for a in RIDGE_ALPHA]
    lasso_scan = [record({"alpha": a}, evaluate(pipeline(Lasso(alpha=a, max_iter=50000,
                                                             tol=1e-8)),
                                               data.X, data.num, data.cv, "regression"))
                  for a in LASSO_ALPHA]
    depth_best, prune_best = best(depth_scan, "r2"), best(prune_scan, "r2")
    ridge_best = best(ridge_scan, "r2")
    tree_best = best([depth_best, prune_best], "r2")
    coefficients = []
    for name, model in [("OLS", pipeline(LinearRegression()))] + [
            (f"Ridge alpha={a:g}", ridge(a)) for a in RIDGE_ALPHA] + [
            (f"Lasso alpha={a:g}", pipeline(Lasso(alpha=a, max_iter=50000, tol=1e-8)))
            for a in LASSO_ALPHA]:
        fitted = model.fit(data.X, data.num)
        coefficients.append({"model": name, "intercept": float(fitted.named_steps["model"].intercept_),
                             **model_details(fitted.named_steps["model"])})
    fitted_pruned = tree(quantile=prune_best["params"]["quantile"]).fit(data.X, data.num)
    model = fitted_pruned.named_steps["model"]
    nodes = []
    t = model.estimator_.tree_
    for i in range(t.node_count):
        nodes.append({"node": i, "feature": data.columns[t.feature[i]] if t.feature[i] >= 0 else None,
                      "threshold": float(t.threshold[i]), "left": int(t.children_left[i]),
                      "right": int(t.children_right[i]), "n": int(t.n_node_samples[i]),
                      "value": float(t.value[i].ravel()[0])})
    return {
        "depth_scan": depth_scan, "prune_scan": prune_scan, "ridge_scan": ridge_scan,
        "lasso_scan": lasso_scan, "depth_best": depth_best, "prune_best": prune_best,
        "tree_best": tree_best, "ridge_best": ridge_best,
        "tree_baseline": next(r for r in depth_scan if r["params"]["depth"] == 3),
        "ridge_baseline": next(r for r in ridge_scan if r["params"]["alpha"] == 1),
        "coefficients": coefficients,
        "representative_tree": {"params": prune_best["params"], "nodes": nodes,
                                "ccp_alpha": model.ccp_alpha_,
                                "path": model.ccp_alphas_.tolist(),
                                "details": model_details(model),
                                "text": export_text(model.estimator_, feature_names=data.columns)},
        "dummy": evaluate(pipeline(DummyRegressor(strategy="mean"), False),
                          data.X, data.num, data.cv, "regression"),
    }
