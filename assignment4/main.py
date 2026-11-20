"""Reproduce all Assignment 4 experiments. Dependencies are pinned in requirements.txt."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from threadpoolctl import threadpool_limits

import ablations
import classify
from common import dump_json, load_data
import regress


def reference_check(data_dir, cls, reg, output):
    """Run the unchanged course baseline as an independent implementation."""
    script = Path(__file__).resolve().parent / "baselines.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--json"],
        cwd=data_dir,
        check=True,
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    text = proc.stdout
    start = text.rfind('\n{')
    reference = json.loads(text[start + 1:])
    mine = {
        "cleveland/cls/SVM (linear)": cls["linear_baseline"]["evaluation"]["metrics"],
        "cleveland/cls/SVM (RBF)": cls["rbf_baseline"]["evaluation"]["metrics"],
        "cleveland/reg/Regression Tree (d=3)": reg["tree_baseline"]["evaluation"]["metrics"],
        "cleveland/reg/Ridge (alpha=1)": reg["ridge_baseline"]["evaluation"]["metrics"],
        "cleveland/reg/Lasso (alpha=0.01)": next(r for r in reg["lasso_scan"]
              if r["params"]["alpha"] == 0.01)["evaluation"]["metrics"],
    }
    rows = []
    for key, own in mine.items():
        for metric, expected in reference[key].items():
            rows.append({"method": key, "metric": metric, "baseline": expected,
                         "ours": own[metric], "difference": own[metric] - expected})
    worst = max(abs(r["difference"]) for r in rows)
    if worst > 0.01:
        raise RuntimeError(f"Baseline reproduction failed: largest difference {worst:g}")
    dump_json(output / "mine.json", {key: {m: own[m] for m in reference[key]}
                                       for key, own in mine.items()})
    (output / "baseline-output.txt").write_text(text, encoding="utf-8")
    return {"rows": rows, "max_absolute_difference": worst}


def parse_args():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=here.parent / "assignment4-data",
                        help="Directory containing the supplied CSV and splits.json")
    parser.add_argument("--output-dir", type=Path, default=here,
                        help="Destination for figures and results")
    parser.add_argument("--experiments-only", action="store_true",
                        help="Write numerical results without tables or figures")
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir, output = args.data_dir.resolve(), args.output_dir.resolve()
    results = output / "results"
    results.mkdir(parents=True, exist_ok=True)
    data = load_data(data_dir)
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        print("Task A: SVM scans", flush=True)
        cls = classify.run(data)
        print("Task B: depth, pruning, and regularization scans", flush=True)
        reg = regress.run(data)
        print("Four ablations and regression-to-classification comparisons", flush=True)
        abla = ablations.run(data, cls, reg)
        print("Nested confirmation using only the fixed course fold groups", flush=True)
        nested = ablations.nested_confirmation(data, cls, reg)
        print("Independent supplied-baseline reproduction", flush=True)
        reference = reference_check(data_dir, cls, reg, results)
    versions = {p: importlib.metadata.version(p)
                for p in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib")}
    metadata = {"seed": 42, "versions": versions, "python": sys.version.split()[0],
                "data_sha256": {name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
                                for name in ("heart_cleveland.csv", "splits.json")},
                "runtime_seconds": time.perf_counter() - started}
    full = {"metadata": metadata, "classification": cls, "regression": reg,
            "ablations": abla, "nested": nested, "reference": reference}
    dump_json(results / "experiments.json", full)
    if not args.experiments_only:
        from outputs import write_outputs
        write_outputs(data, full, output)
    print(json.dumps({"selected_linear": cls["linear_best"]["params"],
                      "linear_auc": cls["linear_best"]["evaluation"]["metrics"]["auc"],
                      "selected_rbf": cls["rbf_best"]["params"],
                      "rbf_auc": cls["rbf_best"]["evaluation"]["metrics"]["auc"],
                      "selected_tree": reg["tree_best"]["params"],
                      "tree_r2": reg["tree_best"]["evaluation"]["metrics"]["r2"],
                      "selected_ridge": reg["ridge_best"]["params"],
                      "ridge_r2": reg["ridge_best"]["evaluation"]["metrics"]["r2"],
                      "baseline_max_difference": reference["max_absolute_difference"],
                      "runtime_seconds": metadata["runtime_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
