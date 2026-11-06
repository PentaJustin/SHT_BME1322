# Assignment3-Blood-Glucose

WangYihao 2023531015

Install and run:

```bash
python -m pip install -r assignment3/requirements.txt
python assignment3/main.py
```

Check interfaces:

```bash
python assignment3/sanity_check.py
```

The experiment uses 2,000 shared random-policy episodes.
Each policy is evaluated on 500 episodes. Each online schedule is trained for
2,000 episodes over five seeds. Outputs go to `assignment3/figures/` and
`assignment3/results/`.

| `main.py` argument | Use | Default |
| --- | --- | --- |
| `--env-dir PATH` | Directory containing the supplied `glucose_env.py` | `assignment3/` |
| `--output-dir PATH` | Destination for `figures/` and `results/` | `assignment3/` |
| `--data-seed N` | Seed for the shared random-policy data | `2026` |
| `--eval-seed-base N` | First of the 500 evaluation environment seeds | `100000` |
| `--online-episodes N` | Episodes for each online schedule and seed; at least 50 | `2000` |

For an environment stored elsewhere:

```bash
python assignment3/main.py --env-dir /path/to/provided/files
```

`assignment3/results/metrics.json` stores the learned tables, policies, and
evaluation metrics. It also records the experiment configuration and dataset
checksum. Other files store numerical tables, visit counts, evaluation episodes,
and online learning curves for the figures.
