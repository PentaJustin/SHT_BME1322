"""Train both MNIST classifiers and evaluate the complete test set."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch
import numpy as np

from bayes_net import BayesNetClassifier, FEATURE_NAMES, FEATURE_PARENTS
from mnist_loader import load_mnist
from naive_bayes import NaiveBayesClassifier


ROOT = Path(__file__).resolve().parent
EXPECTED_SHA256 = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def classification_metrics(y_true, y_pred):
    """Compute ten-class metrics; rows are true labels, columns predictions."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.ndim != 1 or y_true.shape != y_pred.shape or not len(y_true):
        raise ValueError("Expected equally sized, nonempty label vectors")
    if not np.isin(y_true, np.arange(10)).all() or not np.isin(y_pred, np.arange(10)).all():
        raise ValueError("Labels must be integers from 0 to 9")
    confusion = np.zeros((10, 10), dtype=np.int64)
    np.add.at(confusion, (y_true.astype(int), y_pred.astype(int)), 1)
    correct = np.diag(confusion)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    precision = np.divide(correct, predicted, out=np.zeros(10), where=predicted != 0)
    recall = np.divide(correct, support, out=np.zeros(10), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(10), where=(precision + recall) != 0)
    return {
        "accuracy": float(correct.sum() / len(y_true)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": confusion.tolist(),
        "per_class": [
            {"digit": digit, "precision": float(precision[digit]),
             "recall": float(recall[digit]), "f1": float(f1[digit]),
             "support": int(support[digit])}
            for digit in range(10)
        ],
    }


def find_data_dir():
    candidates = (
        ROOT.parent / "assignment2-data" / "mnist",
        ROOT.parent / "assignment2-data" / "assignment2-data" / "mnist",
        Path.cwd() / "assignment2-data" / "mnist",
    )
    for candidate in candidates:
        if (candidate / "train-images-idx3-ubyte.gz").is_file():
            return candidate
    raise FileNotFoundError("MNIST was not found; pass --data-dir PATH_TO_MNIST")


def verify_data(data_dir):
    for name, expected in EXPECTED_SHA256.items():
        actual = hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"MNIST checksum mismatch: {name}")


def confusing_pairs(confusion):
    counts = np.array(confusion, copy=True)
    np.fill_diagonal(counts, 0)
    directional = []
    for flat in np.argsort(-counts.ravel(), kind="stable"):
        true, predicted = divmod(int(flat), 10)
        if counts[true, predicted] == 0 or len(directional) == 6:
            break
        directional.append({"true": true, "predicted": predicted,
                            "count": int(counts[true, predicted])})
    combined = [
        {"digits": [a, b], "count": int(counts[a, b] + counts[b, a])}
        for a in range(10) for b in range(a + 1, 10)
    ]
    combined.sort(key=lambda pair: -pair["count"])
    return directional, combined[:6]


def plot_confusion(confusion, title, destination, vmax):
    confusion = np.asarray(confusion)
    fig, ax = plt.subplots(figsize=(7, 6.3), constrained_layout=True)
    image = ax.imshow(confusion, cmap="Blues", vmin=0, vmax=vmax)
    for r in range(10):
        for c in range(10):
            color = "white" if confusion[r, c] > 0.52 * vmax else "#263544"
            ax.text(c, r, str(confusion[r, c]), ha="center", va="center",
                    fontsize=8, color=color)
    ax.set(xticks=np.arange(10), yticks=np.arange(10), xlabel="Predicted digit",
           ylabel="True digit", title=title)
    fig.colorbar(image, ax=ax, shrink=0.82, label="Number of test images")
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def plot_errors(images, labels, predictions, pairs, title, destination):
    examples = []
    for pair in pairs:
        indices = np.flatnonzero((labels == pair["true"]) & (predictions == pair["predicted"]))
        if len(indices):
            examples.append(int(indices[0]))
    fig, axes = plt.subplots(2, 3, figsize=(8, 5.8), constrained_layout=True)
    fig.suptitle(title)
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, examples):
        ax.imshow(images[index], cmap="gray_r", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(f"True {labels[index]} / predicted {predictions[index]}\nTest index {index}",
                     fontsize=10)
    fig.savefig(destination, dpi=170)
    plt.close(fig)
    return [{"test_index": index, "true": int(labels[index]),
             "predicted": int(predictions[index])} for index in examples]


def plot_network(destination):
    positions = {
        "Y": (4.8, 7), "TL": (0.7, 4.8), "TC": (3.2, 4.8), "TR": (5.7, 4.8),
        "ML": (0.7, 2.8), "MC": (3.2, 2.8), "MR": (5.7, 2.8),
        "BL": (0.7, 0.8), "BC": (3.2, 0.8), "BR": (5.7, 0.8),
        "Aspect": (9.4, 4.8), "LR": (8.3, 1.8), "TB": (10.6, 1.8),
    }
    fig, ax = plt.subplots(figsize=(12, 7.8), constrained_layout=True)
    ax.set(xlim=(-0.7, 12), ylim=(-0.5, 8.2), title="Manually specified Bayesian network")
    ax.axis("off")
    # Curvature keeps class edges visible around the vertical feature chains.
    curvatures = [0, 0, 0, -0.28, -0.30, 0.28, -0.38, -0.42, 0.40, 0, 0.25, 0.32]
    for name, curvature in zip(FEATURE_NAMES, curvatures):
        ax.add_patch(FancyArrowPatch(
            positions["Y"], positions[name], connectionstyle=f"arc3,rad={curvature}",
            arrowstyle="-|>", mutation_scale=13, shrinkA=22, shrinkB=24,
            color="#8293a5", linewidth=1.1, linestyle="--", zorder=1,
        ))
    for child, parent in enumerate(FEATURE_PARENTS):
        if parent is not None:
            ax.add_patch(FancyArrowPatch(
                positions[FEATURE_NAMES[parent]], positions[FEATURE_NAMES[child]],
                arrowstyle="-|>", mutation_scale=17, shrinkA=24, shrinkB=24,
                color="#14608f", linewidth=2.0, zorder=2,
            ))
    for name, position in positions.items():
        ax.add_patch(Ellipse(position, 1.55, 0.72,
                            facecolor="#d6eaf6" if name != "Y" else "#164d70",
                            edgecolor="#164d70", linewidth=1.3, zorder=3))
        ax.text(*position, "Y (digit)" if name == "Y" else name,
                ha="center", va="center", fontsize=11,
                color="white" if name == "Y" else "#15384e", zorder=4)
    ax.text(5.4, -0.20, "Dashed arrows: Y is a parent of every feature.  "
            "Solid arrows: additional feature dependencies.", ha="center", fontsize=10)
    fig.savefig(destination, dpi=170)
    fig.savefig(destination.with_suffix(".svg"))
    plt.close(fig)


def write_tables(metrics, results_dir):
    for key, result in metrics.items():
        np.savetxt(results_dir / f"{key}_confusion.csv", result["confusion_matrix"],
                   fmt="%d", delimiter=",", header=",".join(map(str, range(10))), comments="")
        with (results_dir / f"{key}_per_class.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("digit", "precision", "recall", "f1", "support"))
            writer.writeheader()
            writer.writerows(result["per_class"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Directory containing the four MNIST .gz files")
    parser.add_argument("--output-dir", type=Path, default=ROOT,
                        help="Write figures/ and results/ here (default: beside this script)")
    parser.add_argument("--alpha", type=float, default=1.0, help="Positive Laplace smoothing coefficient")
    args = parser.parse_args()
    data_dir = args.data_dir if args.data_dir is not None else find_data_dir()
    verify_data(data_dir)
    X_train, y_train, X_test, y_test = load_mnist(data_dir)
    train, test = X_train.reshape(-1, 784), X_test.reshape(-1, 784)
    figures = args.output_dir / "figures"
    results_dir = args.output_dir / "results"
    figures.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training: {train.shape}; testing: {test.shape}; alpha: {args.alpha}", flush=True)
    models = {
        "naive_bayes": ("Bernoulli Naive Bayes", NaiveBayesClassifier(args.alpha)),
        "bayes_net": ("Small Bayesian network", BayesNetClassifier(args.alpha)),
    }
    metrics, predictions = {}, {}
    for key, (title, model) in models.items():
        print(f"Training {title}...", flush=True)
        start = perf_counter()
        model.fit(train, y_train)
        fit_seconds = perf_counter() - start
        start = perf_counter()
        predictions[key] = model.predict(test)
        predict_seconds = perf_counter() - start
        result = classification_metrics(y_test, predictions[key])
        result.update({"fit_seconds": fit_seconds, "predict_seconds": predict_seconds})
        result["confused_directions"], result["confused_digit_pairs"] = confusing_pairs(
            result["confusion_matrix"]
        )
        result["examples"] = plot_errors(
            X_test, y_test, predictions[key], result["confused_directions"],
            f"{title}: examples from the six largest directional confusions",
            figures / f"{key}_errors.png",
        )
        metrics[key] = result
        print(f"{title}: accuracy={result['accuracy']:.4%}, "
              f"macro F1={result['macro_f1']:.4%}, fit={fit_seconds:.3f}s, "
              f"predict={predict_seconds:.3f}s", flush=True)
    vmax = max(max(map(max, m["confusion_matrix"])) for m in metrics.values())
    for key, (title, _) in models.items():
        plot_confusion(metrics[key]["confusion_matrix"], title,
                       figures / f"{key}_confusion.png", vmax)
    plot_network(figures / "bayes_net_structure.png")
    write_tables(metrics, results_dir)
    with (results_dir / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("test_index", "true", "naive_bayes", "bayes_net"))
        writer.writerows(zip(range(len(y_test)), y_test,
                             predictions["naive_bayes"], predictions["bayes_net"]))
    output = {
        "settings": {"train_samples": len(y_train), "test_samples": len(y_test),
                     "alpha": args.alpha, "foreground_threshold": 128,
                     "python": platform.python_version(), "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__, "sha256": EXPECTED_SHA256,
                     "feature_names": FEATURE_NAMES, "feature_parents": FEATURE_PARENTS},
        "models": metrics,
    }
    (results_dir / "metrics.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Saved figures and results under {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
