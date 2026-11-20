"""Export the result tables and figures from the completed experiments."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import plot_tree

from classify import GAMMA, RBF_C
from regress import tree

COLORS = ["#21618c", "#bd5a37", "#25836d", "#895399"]


def save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight", metadata={"Software": "Matplotlib"})
    plt.close(fig)


def write_figures(data, experiment, output):
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.constrained_layout.use": True, "axes.titleweight": "bold"})
    cls, reg, abla = (experiment[k] for k in ("classification", "regression", "ablations"))

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    counts = np.bincount(data.num.astype(int), minlength=5)
    bars = ax.bar(range(5), counts, color=[COLORS[0]] + [COLORS[1]] * 4)
    ax.bar_label(bars, padding=3)
    ax.set(xlabel="Angiographic severity label (num)", ylabel="Patients",
           title="Cleveland label distribution", xticks=range(5), ylim=(0, 185))
    save(fig, folder / "label_distribution.png")

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.boxplot([data.frame.loc[data.num == k, "oldpeak"].to_numpy() for k in range(5)],
               tick_labels=list(range(5)), patch_artist=True,
               boxprops={"facecolor": "#d6eaf8"}, medianprops={"color": COLORS[1]})
    ax.set(xlabel="Angiographic severity label (num)", ylabel="Exercise ST depression (oldpeak)",
           title="An exercise-test feature and disease grade")
    save(fig, folder / "feature_relationship.png")

    fig, ax = plt.subplots(figsize=(8, 7))
    corr = data.frame[data.columns].corr().to_numpy()
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set(xticks=range(13), yticks=range(13), xticklabels=data.columns,
           yticklabels=data.columns, title="Descriptive Pearson correlations of coded features")
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
    fig.colorbar(im, ax=ax, shrink=.8, label="Pearson r (pairwise available rows)")
    save(fig, folder / "feature_correlations.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, split, title in zip(axes, ["metrics", "train"], ["Fixed-fold validation AUC", "Training AUC"]):
        grid = np.array([[next(r["evaluation"][split]["auc"] for r in cls["rbf_scan"]
                               if r["params"] == {"C": C, "gamma": gamma})
                          for gamma in GAMMA] for C in RBF_C])
        im = ax.imshow(grid, vmin=.65, vmax=1, cmap="viridis", aspect="auto")
        for row in range(len(RBF_C)):
            for col in range(len(GAMMA)):
                ax.text(col, row, f"{grid[row, col]:.3f}", ha="center", va="center",
                        fontsize=8, color="white" if grid[row, col] < .84 else "black")
        ax.set(xticks=range(len(GAMMA)), xticklabels=[str(g) for g in GAMMA],
               yticks=range(len(RBF_C)), yticklabels=[f"{c:g}" for c in RBF_C],
               xlabel="gamma", ylabel="C", title=title)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.colorbar(im, ax=axes, shrink=.85, label="Mean fold AUC")
    save(fig, folder / "svm_grid.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    x = [r["params"]["C"] for r in cls["linear_scan"]]
    for split, label, color in [("train", "Training", COLORS[1]), ("metrics", "Validation", COLORS[0])]:
        axes[0].semilogx(x, [r["evaluation"][split]["auc"] for r in cls["linear_scan"]],
                         "o-", label=label, color=color)
    axes[0].set(xlabel="C", ylabel="AUC", title="Linear SVM: small sensitivity to C")
    axes[0].legend()
    gamma_rows = sorted([r for r in cls["rbf_scan"] if r["params"]["C"] == 1],
                        key=lambda r: 1/13 if r["params"]["gamma"] == "scale" else r["params"]["gamma"])
    for split, label, color in [("train", "Training", COLORS[1]), ("metrics", "Validation", COLORS[0])]:
        axes[1].plot(range(len(gamma_rows)), [r["evaluation"][split]["auc"] for r in gamma_rows],
                     "o-", label=label, color=color)
    axes[1].set(xticks=range(len(gamma_rows)), xticklabels=[str(r["params"]["gamma"]) for r in gamma_rows],
                xlabel="gamma (ordered; scale is approximately 1/13)", ylabel="AUC",
                title="RBF SVM at C=1: training/validation gap")
    plt.setp(axes[1].get_xticklabels(), rotation=25, ha="right")
    axes[1].legend()
    save(fig, folder / "svm_capacity.png")

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
    for ax, key, label in zip(axes, ["linear_best", "rbf_best"], ["Selected linear SVM", "Selected RBF SVM"]):
        matrix = np.asarray(cls[key]["evaluation"]["confusion"])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=150)
        for row in range(2):
            for col in range(2):
                ax.text(col, row, str(matrix[row, col]), ha="center", va="center",
                        color="white" if matrix[row, col] > 75 else "black", fontsize=14)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["0", "1"], yticklabels=["0", "1"],
               xlabel="Predicted class", ylabel="True class", title=label)
    save(fig, folder / "confusion_matrices.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    depths = [r["params"]["depth"] if r["params"]["depth"] else 12 for r in reg["depth_scan"]]
    for split, label, color in [("train", "Training", COLORS[1]), ("metrics", "Validation", COLORS[0])]:
        axes[0].plot(depths, [r["evaluation"][split]["r2"] for r in reg["depth_scan"]],
                     "o-", label=label, color=color)
    axes[0].set(xlabel="Depth limit (last = unrestricted)", ylabel="R²", title="Tree capacity")
    axes[0].legend()
    axes[1].plot(depths, [np.mean([d["mean_leaf_size"] for d in r["evaluation"]["model_details"]])
                         for r in reg["depth_scan"]], "o-", color=COLORS[2])
    axes[1].set(xlabel="Depth limit (last = unrestricted)", ylabel="Mean training rows per leaf",
                title="Deep trees fit very small leaves")
    q = [r["params"]["quantile"] for r in reg["prune_scan"]]
    axes[2].plot(q, [r["evaluation"]["metrics"]["r2"] for r in reg["prune_scan"]],
                 "o-", color=COLORS[0])
    axes[2].axhline(reg["depth_best"]["evaluation"]["metrics"]["r2"], color=COLORS[1],
                    ls="--", label="Best depth limit")
    axes[2].set(xlabel="Fractional position in training pruning path", ylabel="Validation R²",
                title="Cost-complexity pruning")
    axes[2].legend(fontsize=8)
    for ax in axes[:2]:
        ax.set_xticks([1, 3, 5, 7, 9, 12], ["1", "3", "5", "7", "9", "None"])
    save(fig, folder / "tree_complexity.png")

    fitted = tree(quantile=reg["prune_best"]["params"]["quantile"]).fit(data.X, data.num)
    fig, ax = plt.subplots(figsize=(18, 9))
    plot_tree(fitted.named_steps["model"].estimator_, feature_names=data.columns, filled=True,
              rounded=True, precision=2, impurity=False, fontsize=9, ax=ax)
    ax.set_title("Pruned tree refitted on all 303 rows for interpretation; metrics use held-out folds")
    save(fig, folder / "pruned_tree.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    alphas = [r["params"]["alpha"] for r in reg["ridge_scan"]]
    for split, label, color in [("train", "Training", COLORS[1]), ("metrics", "Validation", COLORS[0])]:
        axes[0].semilogx(alphas, [r["evaluation"][split]["r2"] for r in reg["ridge_scan"]],
                         "o-", color=color, label=label)
    axes[0].set(xlabel="Ridge alpha", ylabel="R²", title="Ridge regularization")
    axes[0].legend()
    coefficients = np.asarray([r["coefficients"] for r in reg["coefficients"] if r["model"].startswith("Ridge")])
    im = axes[1].imshow(coefficients.T, aspect="auto", cmap="RdBu_r", vmin=-.4, vmax=.4)
    axes[1].set(xticks=range(len(alphas)), xticklabels=[f"{a:g}" for a in alphas],
                yticks=range(13), yticklabels=data.columns, xlabel="Ridge alpha",
                title="Standardized feature coefficients")
    plt.setp(axes[1].get_xticklabels(), rotation=50, ha="right")
    fig.colorbar(im, ax=axes[1], shrink=.8, label="Coefficient")
    axes[2].semilogx([r["params"]["alpha"] for r in reg["lasso_scan"]],
                     [r["evaluation"]["metrics"]["r2"] for r in reg["lasso_scan"]],
                     "o-", color=COLORS[2])
    axes[2].axhline(reg["dummy"]["metrics"]["r2"], ls="--", color="gray", label="Training-mean predictor")
    axes[2].set(xlabel="Lasso alpha", ylabel="Validation R²", title="Strong L1 penalty gives a constant")
    axes[2].legend(fontsize=8)
    save(fig, folder / "regularization.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, task, metric, names in [(axes[0], "classification", "auc", ["Linear SVM", "RBF SVM"]),
                                     (axes[1], "regression", "r2", ["Tree", "Ridge"])]:
        rows = [r for r in abla["feature_removal"] if r["task"] == task and "selected" in r["model"]]
        x = np.arange(2)
        ax.bar(x-.18, [r["full"]["metrics"][metric] for r in rows], width=.36, color=COLORS[0], label="13 features")
        ax.bar(x+.18, [r["reduced"]["metrics"][metric] for r in rows], width=.36, color=COLORS[1], label="Without ca/thal")
        ax.set(xticks=x, xticklabels=names, ylabel=metric.upper() if metric == "auc" else "R²",
               title="Classification" if task == "classification" else "Regression")
        ax.legend(fontsize=9)
    save(fig, folder / "feature_ablation.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
    for ax, kernel in zip(axes, ["linear", "rbf"]):
        for suffix, label, color in [("scaled", "Standardized", COLORS[0]), ("raw", "Original units", COLORS[1])]:
            rows = abla["scaling"][f"{kernel}_{suffix}"]["scan"]
            ax.semilogx([r["params"]["C"] for r in rows],
                         [r["evaluation"]["metrics"]["auc"] for r in rows], "o-", label=label, color=color)
        ax.set(xlabel="C", ylabel="Validation AUC", title="Linear SVM" if kernel == "linear" else "RBF SVM; gamma='scale'")
        ax.legend()
    save(fig, folder / "scaling.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
    rows = abla["single_splits"]
    axes[0].plot([r["seed"] for r in rows], [r["r2"] for r in rows], "o-", color=COLORS[1], label="Single 80/20 split")
    axes[0].axhline(reg["tree_baseline"]["evaluation"]["metrics"]["r2"], color=COLORS[0], ls="--", label="Fixed five-fold mean")
    axes[0].set(xlabel="Split seed (tree seed stays 42)", ylabel="R²", xticks=range(10),
                title="Same depth-3 tree, changing the split")
    axes[0].legend(fontsize=8)
    rows = abla["polynomial_scan"]
    axes[1].semilogx([r["params"]["alpha"] for r in rows], [r["evaluation"]["metrics"]["r2"] for r in rows],
                     "o-", color=COLORS[1], label="Quadratic ridge (104 features)")
    axes[1].axhline(reg["ridge_best"]["evaluation"]["metrics"]["r2"], color=COLORS[0], ls="--", label="Linear ridge (13 features)")
    axes[1].set(xlabel="alpha", ylabel="Validation R²", title="Capacity increase with stronger regularization")
    axes[1].legend(fontsize=8)
    save(fig, folder / "split_and_capacity.png")


def metric(row):
    return row["evaluation"]["metrics"]


def detail(row, key):
    return float(np.mean([d[key] for d in row["evaluation"]["model_details"]]))


def number(value):
    return f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value)


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(number(v).replace("|", "\\|").replace("\n", " ") for v in values) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers))] + [line(r) for r in rows])


def params(row):
    return ", ".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}"
                     for k, v in row["params"].items())


def pair(baseline, selected, key):
    return f"{baseline[key]:.4f} / {selected[key]:.4f}"


def write_csv_tables(data, v, folder):
    c, r, a = (v[k] for k in ("classification", "regression", "ablations"))
    exports = {}
    for name, rows in [("linear_scan", c["linear_scan"]), ("rbf_scan", c["rbf_scan"]),
                        ("tree_depth_scan", r["depth_scan"]), ("tree_pruning_scan", r["prune_scan"]),
                        ("ridge_scan", r["ridge_scan"]), ("lasso_diagnostic", r["lasso_scan"]),
                        ("polynomial_scan", a["polynomial_scan"])]:
        flat = []
        for row in rows:
            item = {**row["params"], **metric(row),
                    **{"train_"+k: val for k, val in row["evaluation"]["train"].items()}}
            for key in ("leaves", "depth", "mean_leaf_size", "singleton_leaves", "ccp_alpha", "zero_count"):
                if key in row["evaluation"]["model_details"][0]:
                    values = [d[key] for d in row["evaluation"]["model_details"]]
                    item.update({key+"_mean": float(np.mean(values)), key+"_min": min(values), key+"_max": max(values)})
            flat.append(item)
        exports[name] = flat
    exports["baseline_check"] = v["reference"]["rows"]
    exports["single_splits"] = a["single_splits"]
    exports["regression_as_classifier"] = [{"model": q["model"], "threshold": q["threshold"], **q["metrics"]}
                                             for q in a["transfer"]]
    exports["feature_ablation"] = [{"model": q["model"], "task": q["task"],
                                      **{"full_"+k: z for k, z in q["full"]["metrics"].items()},
                                      **{"reduced_"+k: z for k, z in q["reduced"]["metrics"].items()}}
                                     for q in a["feature_removal"]]
    exports["scaling_scan"] = [{"comparison": name, **q["params"], **metric(q)}
                                for name, scan in a["scaling"].items() for q in scan["scan"]]
    exports["coefficients"] = [{"model": row["model"], "intercept": row["intercept"],
                                 **dict(zip(data.columns, row["coefficients"]))}
                                for row in r["coefficients"]]
    exports["nested_summary"] = [{"model": name, **result["metrics"]} for name, result in v["nested"].items()]
    exports["nested_choices"] = [{"model": name, **row} for name, result in v["nested"].items() for row in result["choices"]]
    exports["error_tails"] = a["error_tails"]
    fold_id = np.zeros(len(data.num), dtype=int)
    for i, (_, test) in enumerate(data.cv):
        fold_id[test] = i
    pred = pd.DataFrame({"row": np.arange(len(data.num)), "fold": fold_id, "num": data.num, "class": data.y})
    major = [("linear_baseline", c["linear_baseline"]["evaluation"]),
             ("rbf_baseline", c["rbf_baseline"]["evaluation"]),
             ("linear_selected", c["linear_best"]["evaluation"]),
             ("rbf_selected", c["rbf_best"]["evaluation"]),
             ("tree_baseline", r["tree_baseline"]["evaluation"]),
             ("tree_selected", r["tree_best"]["evaluation"]),
             ("ridge_selected", r["ridge_best"]["evaluation"])]
    fold_rows = []
    for name, result in major:
        pred[name+"_prediction"] = result["prediction"]
        if "score" in result:
            pred[name+"_score"] = result["score"]
        fold_rows += [{"model": name, **row} for row in result["folds"]]
    exports["fold_metrics"] = fold_rows
    for name, rows in exports.items():
        pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False, float_format="%.12g")
    pred.to_csv(folder / "predictions.csv", index=False, float_format="%.12g")
    pd.DataFrame({"ccp_alpha": r["representative_tree"]["path"]}).to_csv(folder / "representative_pruning_path.csv", index=False)


def markdown_tables(data, v):
    c, r, a, nested = (v[k] for k in ("classification", "regression", "ablations", "nested"))

    ranges = []
    continuous = {"age", "trestbps", "chol", "thalach", "oldpeak"}
    units = {"age": "years", "trestbps": "mm Hg", "chol": "mg/dl", "thalach": "bpm", "oldpeak": "ST depression"}
    for name in data.columns:
        series = data.frame[name]
        ranges.append([name, "continuous" if name in continuous else "coded discrete", units.get(name, "numeric code"),
                       f"{series.min():g}–{series.max():g}", int(series.isna().sum())])
    yield "Feature ranges and missing values", table(["Feature", "Type", "Unit / representation", "Observed range", "Missing"], ranges)

    yield "Baseline reproduction", table(["Method", "Metric", "Reference", "Reproduction", "Difference"],
              [[row["method"].replace("cleveland/cls/", "").replace("cleveland/reg/", ""), row["metric"],
                f"{row['baseline']:.6f}", f"{row['ours']:.6f}", f"{row['difference']:+.8f}"]
               for row in v["reference"]["rows"]])

    cls_rows = []
    for name, bkey, skey in [("Linear SVM", "linear_baseline", "linear_best"), ("RBF SVM", "rbf_baseline", "rbf_best")]:
        base, selected = metric(c[bkey]), metric(c[skey])
        cls_rows.append([name, params(c[bkey]), params(c[skey]),
                         *[pair(base, selected, k) for k in ["accuracy", "precision", "recall", "f1", "auc"]]])
    dummy = c["dummy"]["metrics"]
    cls_rows.append(["Majority predictor", "training majority", "same rule", *[pair(dummy, dummy, k) for k in ["accuracy", "precision", "recall", "f1", "auc"]]])
    yield "Classifier comparison", table(["Model", "Baseline (fixed)", "Selected (scan)", "Accuracy B/S", "Precision B/S", "Recall B/S", "F1 B/S", "AUC B/S"], cls_rows)

    yield "Linear SVM C scan", table(["Linear C", "Training AUC", "Validation AUC", "Validation accuracy"],
              [[row["params"]["C"], row["evaluation"]["train"]["auc"], metric(row)["auc"], metric(row)["accuracy"]]
               for row in c["linear_scan"]])

    gamma_rows = []
    for gamma in ["scale", .0001, .001, .01, .1, 1., 10.]:
        default = next(q for q in c["rbf_scan"] if q["params"] == {"C": 1., "gamma": gamma})
        chosen = max([q for q in c["rbf_scan"] if q["params"]["gamma"] == gamma], key=lambda q: metric(q)["auc"])
        gamma_rows.append([gamma, default["evaluation"]["train"]["auc"], metric(default)["auc"],
                           default["evaluation"]["train"]["auc"]-metric(default)["auc"],
                           chosen["params"]["C"], metric(chosen)["auc"]])
    yield "RBF gamma scan", table(["gamma", "Train AUC at C=1", "CV AUC at C=1", "Gap", "Best C in this column", "Best CV AUC"], gamma_rows)

    class_rows = []
    for name, row in [("Linear baseline", c["linear_baseline"]), ("Linear selected", c["linear_best"]),
                      ("RBF baseline", c["rbf_baseline"]), ("RBF selected", c["rbf_best"])]:
        m = metric(row)
        class_rows += [[name, 0, m["accuracy"], m["negative_precision"], m["specificity"], m["negative_f1"], m["auc"]],
                       [name, 1, m["accuracy"], m["precision"], m["recall"], m["f1"], m["auc"]]]
    yield "Per-class metrics", table(["Model", "Class", "Accuracy", "Precision", "Recall", "F1", "AUC"], class_rows)

    yield "Nested classifier metrics", table(["Model", "Scan maximum AUC", "Nested AUC", "Nested accuracy", "Nested F1"],
              [[name, metric(c[key])["auc"], nested[name]["metrics"]["auc"], nested[name]["metrics"]["accuracy"], nested[name]["metrics"]["f1"]]
               for name, key in [("Linear SVM", "linear_best"), ("RBF SVM", "rbf_best")]])

    yield "Nested classifier selections", table(["Outer fold", "Linear selected C", "Predicted positives", "Largest decision score", "RBF selected parameters"],
              [[i, nested["Linear SVM"]["choices"][i]["selected"], nested["Linear SVM"]["choices"][i]["predicted_positives"],
                nested["Linear SVM"]["choices"][i]["score_max"], nested["RBF SVM"]["choices"][i]["selected"]] for i in range(5)])

    reg_rows = []
    lasso_base = next(q for q in r["lasso_scan"] if q["params"]["alpha"] == .01)
    lasso_best = max(r["lasso_scan"], key=lambda q: metric(q)["r2"])
    for name, baseline, selected in [("Tree", r["tree_baseline"], r["tree_best"]),
                                      ("Ridge", r["ridge_baseline"], r["ridge_best"]),
                                      ("Lasso diagnostic", lasso_base, lasso_best)]:
        reg_rows.append([name, params(baseline), params(selected), *[pair(metric(baseline), metric(selected), k) for k in ["r2", "mae", "rmse"]]])
    rd = r["dummy"]["metrics"]
    reg_rows.append(["Training-mean predictor", "training-fold mean", "same rule", *[pair(rd, rd, k) for k in ["r2", "mae", "rmse"]]])
    yield "Regressor comparison", table(["Model", "Baseline (fixed)", "Selected (scan)", "R² B/S", "MAE B/S", "RMSE B/S"], reg_rows)

    yield "Tree depth scan", table(["Depth limit", "Fitted depth (mean)", "Leaves (mean)", "Rows/leaf (mean)", "Train R²", "CV R²", "MAE", "RMSE"],
              [[str(q["params"]["depth"]), detail(q, "depth"), detail(q, "leaves"), detail(q, "mean_leaf_size"),
                q["evaluation"]["train"]["r2"], metric(q)["r2"], metric(q)["mae"], metric(q)["rmse"]] for q in r["depth_scan"]])

    prune_rows = []
    for q in r["prune_scan"]:
        details = q["evaluation"]["model_details"]
        alpha = [z["ccp_alpha"] for z in details]
        prune_rows.append([q["params"]["quantile"], f"{min(alpha):.5f}–{max(alpha):.5f}", detail(q,"leaves"), detail(q,"depth"),
                           metric(q)["r2"], metric(q)["mae"], metric(q)["rmse"]])
    yield "Tree pruning scan", table(["Path position q", "Fold alpha range", "Leaves (mean)", "Depth (mean)", "CV R²", "MAE", "RMSE"], prune_rows)

    yield "Ridge regularization", table(["Ridge alpha", "Train R²", "CV R²", "MAE", "RMSE"],
              [[f"{q['params']['alpha']:g}", q["evaluation"]["train"]["r2"], metric(q)["r2"], metric(q)["mae"], metric(q)["rmse"]] for q in r["ridge_scan"]])

    coef = {row["model"]: row for row in r["coefficients"]}
    ridge_key = f"Ridge alpha={r['ridge_best']['params']['alpha']:g}"
    lasso01 = next(q for q in r["lasso_scan"] if q["params"]["alpha"] == .1)
    select_count = np.sum(np.asarray([z["coefficients"] for z in lasso01["evaluation"]["model_details"]]) != 0, axis=0)
    yield "Linear model coefficients", table(["Feature", "OLS coefficient", "Selected ridge", "Lasso alpha=0.1", "Lasso selected folds /5"],
              [[name, coef["OLS"]["coefficients"][i], coef[ridge_key]["coefficients"][i], coef["Lasso alpha=0.1"]["coefficients"][i], int(select_count[i])]
               for i, name in enumerate(data.columns)])

    yield "Lasso coefficient sparsity", table(["Lasso alpha", "CV R²", "MAE", "RMSE", "Exact-zero coefficients (full fit)", "Exact-zero range across folds"],
              [[f"{q['params']['alpha']:g}", metric(q)["r2"], metric(q)["mae"], metric(q)["rmse"], coef[f"Lasso alpha={q['params']['alpha']:g}"]["zero_count"],
                f"{min(z['zero_count'] for z in q['evaluation']['model_details'])}–{max(z['zero_count'] for z in q['evaluation']['model_details'])}"] for q in r["lasso_scan"]])

    corr = data.frame[data.columns].corr()
    pairs = sorted([(abs(corr.iloc[i,j]), data.columns[i], data.columns[j], corr.iloc[i,j])
                    for i in range(13) for j in range(i)], reverse=True)
    yield "Feature correlations", table(["Feature pair", "Pearson r"], [[f"{p[1]} / {p[2]}", p[3]] for p in pairs[:5]])

    depth3, depth4 = [next(q for q in r["depth_scan"] if q["params"]["depth"] == d) for d in (3,4)]
    yield "Tree error decomposition", table(["Depth", "R²", "MAE", "Rows with absolute error >1", "Share of squared error", "Share of absolute error"],
              [[q["params"]["depth"], metric(q)["r2"], metric(q)["mae"], tail["n_over_one"], tail["squared_share"], tail["absolute_share"]]
               for q, tail in zip([depth3, depth4], a["error_tails"])])

    yield "Nested regressor metrics", table(["Main regressor", "Scan maximum R²", "Nested R²", "Nested MAE", "Nested RMSE"],
              [[name, metric(r[key])["r2"], nested[name]["metrics"]["r2"], nested[name]["metrics"]["mae"], nested[name]["metrics"]["rmse"]]
               for name, key in [("Tree", "tree_best"), ("Ridge", "ridge_best")]])

    feature_rows = []
    for q in a["feature_removal"]:
        k = "auc" if q["task"] == "classification" else "r2"
        feature_rows.append([q["model"], "AUC" if k=="auc" else "R²", q["full"]["metrics"][k], q["reduced"]["metrics"][k],
                             f"{q['reduced']['metrics'][k]-q['full']['metrics'][k]:+.4f}"])
    yield "Feature removal", table(["Model / settings", "Metric", "13 features", "Without ca/thal", "Change"], feature_rows)

    scale_rows = []
    for name, q in a["scaling"].items():
        scale_rows.append([name, metric(q["at_C1"])["auc"], q["best"]["params"]["C"], metric(q["best"])["auc"]])
    yield "Standardization", table(["Kernel / units", "AUC at C=1", "Best scanned C", "Best scanned AUC"], scale_rows)

    yield "Random holdout splits", table(["80/20 split seed", "R²", "MAE", "RMSE"], [[q["seed"],q["r2"],q["mae"],q["rmse"]] for q in a["single_splits"]])

    yield "Quadratic features", table(["Quadratic ridge alpha", "CV R²", "MAE", "RMSE"], [[q["params"]["alpha"],metric(q)["r2"],metric(q)["mae"],metric(q)["rmse"]] for q in a["polynomial_scan"]])

    yield "Regression scores and classification thresholds", table(["Regressor", "Threshold (>t)", "Continuous-score AUC", "Accuracy", "F1", "Sensitivity", "Specificity"],
              [[q["model"],q["threshold"],q["metrics"]["auc"],q["metrics"]["accuracy"],q["metrics"]["f1"],q["metrics"]["recall"],q["metrics"]["specificity"]] for q in a["transfer"]])


def write_outputs(data, experiment, output):
    results = output / "results"
    write_csv_tables(data, experiment, results)
    tables = ["# Experiment tables"]
    tables.extend(f"## {title}\n\n{body}" for title, body in markdown_tables(data, experiment))
    (results / "tables.md").write_text("\n\n".join(tables) + "\n", encoding="utf-8")
    write_figures(data, experiment, output)
