# Assignment2-MNIST

WangYihao 2023531015

Run these commands from the repository root:

```bash
python -m pip install -r assignment2/requirements.txt
python assignment2/main.py
```

Place the four MNIST `.gz` image and label files in `assignment2-data/mnist/`
beside `assignment2/`. The data search also accepts the extracted layout
`assignment2-data/assignment2-data/mnist/`. An explicit path can be used:

```bash
python assignment2/main.py --data-dir assignment2-data/mnist
```

| `main.py` argument  | Use                                                     | Default                    |
| --------------------- | ------------------------------------------------------- | -------------------------- |
| `--data-dir PATH`   | Directory containing the four MNIST `.gz` files       | Search the two paths above |
| `--alpha A`         | Positive smoothing coefficient for both models          | `1.0`                    |
| `--output-dir PATH` | Destination for generated `figures/` and `results/` | `assignment2/`           |

`main.py` trains both models, prints accuracy and macro F1, and writes the
confusion matrices, error images, metrics, and predictions to the output directory.
