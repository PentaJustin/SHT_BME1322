# Medical data classification and regression

Python 3.13 was used for the recorded results. Install the dependencies:

```bash
python3 -m pip install -r assignment4/requirements.txt
```

Place the supplied `heart_cleveland.csv` and `splits.json` in `assignment4-data/`.
Run the experiments, baseline checks, and export the tables and figures.

```bash
python3 assignment4/main.py
```

The default data directory is `assignment4-data/` beside `assignment4/`.
An explicit data path and output directory can be selected:

```bash
python3 assignment4/main.py --data-dir assignment4-data --output-dir output
```

The output directory defaults to the script's directory. It receives `figures/` and
`results/`. `results/tables.md` contains the tables from the report in order.
The other results include parameter scans, per-fold metrics, per-row predictions,
baseline differences, and environment versions. A complete run takes about one minute on the recorded environment.

Use `--experiments-only` to produce numerical results without exporting tables or figures:

```bash
python3 assignment4/main.py --data-dir assignment4-data --experiments-only
```

`results/mine.json` contains independently reproduced baseline metrics.
The unchanged reference script can check them directly:

```bash
cd assignment4-data
python3 ../assignment4/baselines.py --verify ../assignment4/results/mine.json
```
