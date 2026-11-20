"""Four required ablations and the regression-to-classification comparison."""

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from classify import svm
from common import best, classification_metrics, evaluate, mean_metrics, record, regression_metrics
from regress import ridge, tree


def chosen_tree(params):
    return tree(quantile=params["quantile"]) if "quantile" in params else tree(params["depth"])


def run(data, cls, reg):
    configurations = [
        ("Linear SVM baseline", svm("linear"), cls["linear_baseline"]["evaluation"], "classification"),
        ("RBF SVM baseline", svm("rbf"), cls["rbf_baseline"]["evaluation"], "classification"),
        ("Tree baseline", tree(3), reg["tree_baseline"]["evaluation"], "regression"),
        ("Ridge baseline", ridge(1), reg["ridge_baseline"]["evaluation"], "regression"),
        ("Linear SVM selected", svm("linear", **cls["linear_best"]["params"]), cls["linear_best"]["evaluation"], "classification"),
        ("RBF SVM selected", svm("rbf", **cls["rbf_best"]["params"]), cls["rbf_best"]["evaluation"], "classification"),
        ("Tree selected", chosen_tree(reg["tree_best"]["params"]), reg["tree_best"]["evaluation"], "regression"),
        ("Ridge selected", ridge(**reg["ridge_best"]["params"]), reg["ridge_best"]["evaluation"], "regression"),
    ]
    keep = [i for i, name in enumerate(data.columns) if name not in ("ca", "thal")]
    features = []
    for name, model, full, task in configurations:
        reduced = evaluate(model, data.X[:, keep], data.y if task == "classification" else data.num,
                           data.cv, task)
        features.append({"model": name, "task": task, "full": full, "reduced": reduced})

    scaling = {}
    # Shared C values within each comparison; include low C after unit changes.
    for kernel, values in [("linear", [0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0]),
                           ("rbf", [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])]:
        for scaled in (True, False):
            scans = [record({"C": C, "gamma": "scale", "scaled": scaled},
                            evaluate(svm(kernel, C, "scale", scaled), data.X, data.y,
                                     data.cv, "classification")) for C in values]
            scaling[f"{kernel}_{'scaled' if scaled else 'raw'}"] = {
                "scan": scans, "best": best(scans, "auc"),
                "at_C1": next(r for r in scans if r["params"]["C"] == 1),
            }
    tree_scaled = evaluate(tree(3, scale=True), data.X, data.num, data.cv, "regression")
    splits = []
    for seed in range(10):
        train, test = train_test_split(np.arange(len(data.num)), test_size=0.2, random_state=seed)
        fitted = tree(3).fit(data.X[train], data.num[train])
        splits.append({"seed": seed, "n_test": len(test),
                       **regression_metrics(data.num[test], fitted.predict(data.X[test]))})
    r2s = [r["r2"] for r in splits]
    polynomial = [record({"alpha": a}, evaluate(ridge(a, degree=2), data.X, data.num,
                                                 data.cv, "regression"))
                  for a in [1.0, 10.0, 100.0, 1000.0, 10000.0]]

    # Preserve each fitted regressor's continuous predictions as ranking scores.
    transfers = []
    for name, result in [("Ridge", reg["ridge_best"]["evaluation"]),
                          ("Tree", reg["tree_best"]["evaluation"])]:
        prediction = np.asarray(result["prediction"])
        for threshold in [0.3, 0.5, 0.7, 1.0]:
            labels = (prediction > threshold).astype(int)
            by_fold = [classification_metrics(data.y[test], labels[test], prediction[test])
                       for _, test in data.cv]
            transfers.append({"model": name, "threshold": threshold,
                              "metrics": mean_metrics(by_fold)})

    # Squared-error tail contributions explain an R2/MAE ordering reversal.
    error_tails = []
    for d in (3, 4):
        result = next(r for r in reg["depth_scan"] if r["params"]["depth"] == d)["evaluation"]
        pred = np.asarray(result["prediction"])
        error = np.abs(data.num - pred)
        large = error > 1
        worst = int(np.argmax(error))
        error_tails.append({"depth": d, "n_over_one": int(large.sum()),
                            "squared_share": float(np.sum(error[large] ** 2) / np.sum(error ** 2)),
                            "absolute_share": float(error[large].sum() / error.sum()),
                            "worst_row": worst, "worst_true": float(data.num[worst]),
                            "worst_prediction": float(pred[worst]), "worst_error": float(error[worst])})
    return {"feature_removal": features, "scaling": scaling,
            "tree_scaled": tree_scaled, "single_splits": splits,
            "split_summary": {"min": float(min(r2s)), "max": float(max(r2s)),
                              "std": float(np.std(r2s, ddof=1)), "mean": float(np.mean(r2s))},
            "polynomial_scan": polynomial, "polynomial_best": best(polynomial, "r2"),
            "transfer": transfers, "error_tails": error_tails}


def nested_confirmation(data, cls, reg):
    """Tune within the remaining four course folds; never form random new folds."""
    from classify import GAMMA, LINEAR_C, RBF_C
    from regress import DEPTHS, PRUNE_QUANTILES, RIDGE_ALPHA

    families = {
        "Linear SVM": ("classification", [(str(C), svm("linear", C)) for C in LINEAR_C]),
        "RBF SVM": ("classification", [(f"C={C:g}, gamma={g}", svm("rbf", C, g))
                                          for C in RBF_C for g in GAMMA]),
        "Tree": ("regression", [(f"depth={d}", tree(d)) for d in DEPTHS] +
                 [(f"prune quantile={q}", tree(quantile=q)) for q in PRUNE_QUANTILES]),
        "Ridge": ("regression", [(f"alpha={a:g}", ridge(a)) for a in RIDGE_ALPHA]),
    }
    result = {}
    for name, (task, candidates) in families.items():
        y = data.y if task == "classification" else data.num
        metric = "auc" if task == "classification" else "r2"
        outer_rows, choices = [], []
        for outer, (train, test) in enumerate(data.cv):
            # Map the original fold groups into this outer training subset.
            lookup = {int(original): local for local, original in enumerate(train)}
            inner = []
            for j, (_, group) in enumerate(data.cv):
                if j == outer:
                    continue
                val = np.array([lookup[int(i)] for i in group], dtype=int)
                inner.append((np.setdiff1d(np.arange(len(train)), val), val))
            trials = [(label, model, evaluate(model, data.X[train], y[train], inner, task))
                      for label, model in candidates]
            label, model, inner_result = max(trials, key=lambda r: r[2]["metrics"][metric])
            fitted = clone(model).fit(data.X[train], y[train])
            prediction = fitted.predict(data.X[test])
            scores = (fitted.decision_function(data.X[test]) if task == "classification" else None)
            outer_rows.append(classification_metrics(y[test], prediction, scores)
                              if task == "classification" else regression_metrics(y[test], prediction))
            choice = {"outer_fold": outer, "selected": label,
                      "inner_score": inner_result["metrics"][metric]}
            if task == "classification":
                choice.update(predicted_positives=int(np.sum(prediction == 1)),
                              score_min=float(np.min(scores)), score_max=float(np.max(scores)))
            choices.append(choice)
        result[name] = {"metrics": mean_metrics(outer_rows), "folds": outer_rows, "choices": choices}
    return result
