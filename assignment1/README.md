# Assignment1-Gomoku

WangYihao 2023531015

Run these commands from repo base:

```bash
python assignment1/main.py --mode human-human --board 15 --win 5
python assignment1/main.py --mode human-ai --gui --board 15 --win 5
python assignment1/main.py --mode human-ai --human-color 2 --board 15 --win 5
python assignment1/main.py --mode ai-ai --ai-white assignment1/random_ai.py --board 15 --win 5 --quiet
python assignment1/arena.py assignment1/gomoku_ai.py assignment1/random_ai.py --board 15 --win 5 --time 1 --games 2 --quiet
```

`main.py` arguments:

| Argument            | Use                                         | Default                      |
| ------------------- | ------------------------------------------- | ---------------------------- |
| `--mode`          | `human-human`, `human-ai`, or `ai-ai` | `human-ai`                 |
| `--board N`       | Board side length                           | `15`                       |
| `--win K`         | line length needed to win                   | `5`                        |
| `--time T`        | AI time limit per move, in seconds          | `5.0`                      |
| `--human-color P` | Human plays `1` (black) or `2` (white)  | `1`                        |
| `--ai-black PATH` | Python file for black AI                    | `assignment1/gomoku_ai.py` |
| `--ai-white PATH` | Python file for white AI                    | `assignment1/gomoku_ai.py` |
| `--gui`           | Clickable board with coordinate entry       | Off                          |
| `--quiet`         | Hide terminal boards in AI versus AI mode   | Off                          |

Without `--gui`, human moves are entered as zero-based `row col`; enter `q` to stop. The `--gui` board accepts mouse clicks or the same `row col` input.

`arena.py` takes two AI file paths and accepts `--board N`, `--win K`, `--time T`, `--games G`, and `--quiet`. Defaults are `15`, `5`, `5.0`, `2`, and off, respectively.
