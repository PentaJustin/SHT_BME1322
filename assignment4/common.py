"""Data validation, fold-local pipelines, and shared evaluation for Assignment 4."""

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

SEED = 42
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]


@dataclass
class Dataset:
    frame: pd.DataFrame
    X: np.ndarray
    num: np.ndarray
    y: np.ndarray
    cv: list
    columns: list


def validate_folds(folds, n):
    """Reject duplicate, missing, out-of-range, or noninteger test indices."""
    flat = [i for fold in folds for i in fold]
    if len(folds) != 5 or any(not fold for fold in folds):
        raise ValueError("Five nonempty fixed test folds are required")
    if any(type(i) is not int for i in flat) or sorted(flat) != list(range(n)):
        raise ValueError("Test folds must partition all row indices exactly once")
    all_idx = np.arange(n)
    return [(np.setdiff1d(all_idx, test), np.asarray(test, dtype=int))
            for test in folds]


def load_data(data_dir):
    data_dir = Path(data_dir).expanduser().resolve()
    frame = pd.read_csv(data_dir / "heart_cleveland.csv")
    if list(frame.columns) != FEATURES + ["num"] or len(frame) != 303:
        raise ValueError("Expected the supplied 303-row Cleveland CSV in original row order")
    X = frame[FEATURES].to_numpy(dtype=float)
    num = frame["num"].to_numpy(dtype=float)
    if np.isinf(X).any() or not np.isin(num, np.arange(5)).all():
        raise ValueError("Invalid feature or target values")
    spec = json.loads((data_dir / "splits.json").read_text())["cleveland"]
    if spec["n"] != len(frame):
        raise ValueError("CSV and split row counts differ")
    cv = validate_folds(spec["folds"], len(frame))
    return Dataset(frame, X, num, (num > 0).astype(int), cv, FEATURES.copy())


def pipeline(model, scale=True, degree=1):
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    if degree == 2:
        steps += [("polynomial", PolynomialFeatures(2, include_bias=False)),
                  ("poly_scale", StandardScaler())]
    steps.append(("model", model))
    return Pipeline(steps)


def classification_metrics(y, prediction, score):
    """Positive class is 1; reversing both labels and scores gives class-0 AUC."""
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "auc": float(roc_auc_score(y, score)),
        "hard_auc": float(roc_auc_score(y, prediction)),
        "negative_precision": float(precision_score(y, prediction, pos_label=0, zero_division=0)),
        "specificity": float(recall_score(y, prediction, pos_label=0, zero_division=0)),
        "negative_f1": float(f1_score(y, prediction, pos_label=0, zero_division=0)),
    }


def regression_metrics(y, prediction):
    mse = float(mean_squared_error(y, prediction))
    return {"r2": float(r2_score(y, prediction)),
            "mae": float(mean_absolute_error(y, prediction)),
            "mse": mse, "rmse": float(np.sqrt(mse))}


def mean_metrics(rows):
    result = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    # The supplied baseline takes sqrt(mean fold MSE), not mean(fold RMSE).
    if "mse" in result:
        result["rmse"] = float(np.sqrt(result["mse"]))
    return result


def model_details(model):
    result = {}
    if hasattr(model, "coef_"):
        result["coefficients"] = np.asarray(model.coef_).ravel().tolist()
        result["zero_count"] = int(np.sum(np.asarray(model.coef_) == 0))
    if hasattr(model, "n_support_"):
        result["support_vectors"] = int(np.sum(model.n_support_))
    tree = getattr(model, "estimator_", model)
    if hasattr(tree, "get_n_leaves"):
        leaves = tree.tree_.children_left == -1
        sizes = tree.tree_.n_node_samples[leaves]
        result.update(leaves=int(tree.get_n_leaves()), depth=int(tree.get_depth()),
                      mean_leaf_size=float(np.mean(sizes)), min_leaf_size=int(sizes.min()),
                      singleton_leaves=int(np.sum(sizes == 1)))
    if hasattr(model, "ccp_alpha_"):
        result["ccp_alpha"] = float(model.ccp_alpha_)
    return result


def evaluate(estimator, X, y, cv, task):
    """Fit once per fold and retain predictions for independent verification."""
    pred = np.full(len(y), np.nan)
    scores = np.full(len(y), np.nan) if task == "classification" else None
    fold_rows, training, details = [], [], []
    seen = np.zeros(len(y), dtype=int)
    for fold, (train, test) in enumerate(cv):
        if np.intersect1d(train, test).size:
            raise ValueError("Training and test rows overlap")
        fitted = clone(estimator).fit(X[train], y[train])
        pred[test] = fitted.predict(X[test])
        seen[test] += 1
        if task == "classification":
            if hasattr(fitted, "decision_function"):
                score = fitted.decision_function(X[test])
                train_score = fitted.decision_function(X[train])
            else:
                positive = int(np.flatnonzero(fitted.classes_ == 1)[0])
                score = fitted.predict_proba(X[test])[:, positive]
                train_score = fitted.predict_proba(X[train])[:, positive]
            scores[test] = score
            metrics = classification_metrics(y[test], pred[test], score)
            training.append(classification_metrics(y[train], fitted.predict(X[train]), train_score))
        else:
            metrics = regression_metrics(y[test], pred[test])
            training.append(regression_metrics(y[train], fitted.predict(X[train])))
        fold_rows.append({"fold": fold, "n_train": len(train), "n_test": len(test), **metrics})
        details.append(model_details(fitted.named_steps["model"]))
    if not np.all(seen == 1) or not np.isfinite(pred).all():
        raise ValueError("Evaluation test folds must cover every row exactly once")
    metric_rows = [{k: v for k, v in r.items() if k not in ("fold", "n_train", "n_test")}
                   for r in fold_rows]
    pooled = (classification_metrics(y, pred, scores) if task == "classification"
              else regression_metrics(y, pred))
    result = {"metrics": mean_metrics(metric_rows), "train": mean_metrics(training),
              "folds": fold_rows, "model_details": details,
              "prediction": pred.tolist(), "pooled": pooled}
    if scores is not None:
        result["score"] = scores.tolist()
        result["confusion"] = confusion_matrix(y, pred, labels=[0, 1]).tolist()
    return result


def record(params, result):
    return {"params": params, "evaluation": result}


def best(records, metric):
    # Stable tie breaking keeps the first, simpler candidate in ordered grids.
    return max(records, key=lambda row: row["evaluation"]["metrics"][metric])


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
