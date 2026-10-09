# Gomoku Game with AI

WangYihao 2023531015

## 1. Overall design

The system plays Gomoku on an $N\times N$ board, with the first line of at least $K$ stones winning. Lines may be horizontal, vertical, or diagonal. A full board without a winning line is a draw. Human versus human, human versus AI, and AI versus AI play are available. Players can enter row and column coordinates in the terminal or use a clickable board; the mouse window also accepts typed coordinates. The game component manages turns and legal moves and checks the four line directions after each move.

The `--board` and `--win` options supply $N$ and $K$ to both the game and the AI. In AI versus AI play, each side may be loaded from a separate Python file. The AI also uses the course protocol, `GomokuAI(player_id, board_size, win_length)` and `get_move(board, last_opponent_move, time_limit)`, so it can be loaded by the referee. Coordinates are zero-based, and the AI searches on its own board copy.

## 2. AI algorithm

For each turn, the AI copies the current board and keeps an empty square near the center as a legal fallback. On an empty board, it plays the center immediately. Otherwise, it considers empty squares next to existing stones and first checks whether any of them wins at once:

```python
cells = self._candidate_cells(work)
for move in cells:
    self._check_time()
    if self._would_win(work, move, self.player_id):
        return move
```

The same one-move test is then applied to the opponent. If there is one winning square for the opponent, the AI blocks it; if there are several, it searches among those defensive moves. Immediate wins and blocks are checked first because missing them could end the game on the next turn.

For positions that still need a search, local attack and defense scores put the candidate moves in order. The AI keeps at most 12 at the root. It then runs a short Monte Carlo tree search (MCTS) to adjust their order before MiniMax begins:

```python
moves = self._ordered_moves(work, self.player_id, cells, limit=12)
moves = self._mcts_order(work, moves, time_limit)
```

MCTS uses UCT to choose a branch, adds one move, plays a short continuation, and updates the visit statistics along that path. UCT balances the average simulated result with trying branches visited less often; at an opponent node, it favors outcomes better for the opponent. This step uses at most 96 simulations and at most 20% of the move limit, capped at 0.35 seconds. The moves visited more often are tried earlier by MiniMax. A completed MiniMax iteration makes the final choice.

The ordered moves enter depth-limited MiniMax with alpha-beta pruning. The AI is MAX and the opponent is MIN; each later node considers at most eight nearby moves. A win or loss gets a large terminal value, while a position at the depth limit is estimated by the evaluation function. Each candidate is played on the private board, followed by a recursive search of the opponent's reply, then undone. This is the MAX branch; a MIN branch similarly updates its upper bound, beta:

```python
for r, c in moves:
    board[r][c] = player
    try:
        value = self._alphabeta(board, depth - 1, alpha, beta,
                                3 - player, (r, c), ply + 1)
    finally:
        board[r][c] = 0
    best = max(best, value)
    alpha = max(alpha, best)
    if alpha >= beta:
        break
```

Alpha is the best value MAX can already secure and beta is the best limit MIN can impose. Once alpha reaches beta, the remaining moves at that node cannot improve the result and are pruned.

The AI searches depths one through four in order. After each *completed* depth, its chosen move becomes the first move considered at the next depth:

```python
best_move = moves[0]
for depth in range(1, 5):
    move, _ = self._search_root(work, moves, depth)
    best_move = move
    moves.remove(move)
    moves.insert(0, move)
```

The AI sets an internal deadline at 78% of the given time limit. If a deeper iteration is interrupted, the move from the last completed depth remains available; if time runs out earlier, the AI still has a legal fallback.

At a depth cutoff, the evaluation scans every horizontal, vertical, and diagonal window of length $K$. Windows containing both colors or no stones are skipped. For a window containing stones of just one color, the main score is:

```python
if mine:
    score += 10 * (9**mine) * (2 + open_ends)
else:
    score -= 12 * (9**theirs) * (2 + open_ends)
```

The score grows with the number of stones and with empty cells just beyond the window's ends; the larger opponent weight gives a slight defensive preference. The evaluation also records distinct empty squares that would complete a $K$-line, giving more weight to an immediate win or to multiple winning squares that one block cannot cover. Because the windows are built from the supplied $N$ and $K$, the same evaluation works for different board sizes and winning lengths.

## 3. Experimental evaluation

All games used a 0.5-second limit per move. Against the supplied `random_ai.py`, 20 games were played at each setting, with this AI playing black 10 times and white 10 times. The random opponent used seeds 20261008 to 20261027. Mean thinking time measures this AI's `get_move` calls.

| Board and target        | Games | Wins | Draws | Losses | Win rate | Mean time per AI move |
| ----------------------- | ----: | ---: | ----: | -----: | -------: | --------------------: |
| $9\times9$, $K=4$   |    20 |   20 |     0 |      0 |     100% |               80.8 ms |
| $15\times15$, $K=5$ |    20 |   20 |     0 |      0 |     100% |              192.1 ms |

Six self-play games used $9\times9$, $K=4$, with six different preset black opening moves near the center. The same AI controlled both colors in every game. Black won six, white won none, and there were no draws. Mean game length was 9.7 moves, and mean thinking time was 88.1 ms per AI move. No run ended through an illegal move, exception, or timeout.

For AI-versus-AI evaluation, this AI played a window-search baseline that uses depth-limited alpha-beta search and $K$-window evaluation without MCTS. Each board setting used three preset black openings near the center. Each opening was played twice, with the AIs exchanging colors. The time limit was 0.5 seconds per move. Mean game length includes the preset opening; mean thinking time counts only moves chosen by an AI.

| Board and target        | Games | MCTS wins (black/white) | Window-search wins (black/white) | Draws | Mean game length | Mean thinking time per move (MCTS / window-search) |
| ----------------------- | ----: | ----------------------: | -------------------------------: | ----: | ---------------: | -------------------------------------------------: |
| $9\times9$, $K=4$   |     6 |                 3 (3/0) |                          3 (3/0) |     0 |       10.3 moves |                                     93.8 / 11.4 ms |
| $15\times15$, $K=5$ |     6 |                 5 (2/3) |                          1 (0/1) |     0 |       28.0 moves |                                    241.3 / 41.9 ms |

The $9\times9$ openings were $(4,4)$, $(3,4)$, and $(4,3)$; the $15\times15$ openings were $(7,7)$, $(6,7)$, and $(7,6)$. No game ended through an illegal move, exception, or timeout.

## 4. Discussion and reflection

On the $9\times9$ board, every winner played black. Window-search won all three games in which it had the preset first move, while MCTS won all three when the colors were reversed. These games ended after only 9 to 11 moves: with $K=4$, a short line can become an immediate threat quickly. The window-search AI already checks direct wins and blocks and scores nearby $K$-cell windows, so it can handle these local decisions with little search time. Its wins here are more closely associated with moving first than with the absence of MCTS.

On the $15\times15$ board with $K=5$, games lasted longer and the MCTS AI won with either color. There are more possible developing lines, so ordering candidate moves using short rollouts may help the subsequent alpha-beta search spend its time on useful branches. The MCTS version also evaluates distinct winning cells and forks and searches one depth further than window-search. These differences may contribute to the five wins and cannot be separated by this comparison. MCTS only orders root moves; the completed MiniMax search still selects the move.

The MCTS AI took more time per move in both settings. On the smaller board, the extra rollout time gave no measured advantage over the three chosen openings, and short simulations may give noisy guidance when a forced tactical sequence is nearby. On the larger board, the added computation was associated with more wins in this six-game test. The color split and small number of games limit conclusions about general playing strength.

### Algorithm reference

The algorithmic framework follows the course Chapter 4 slides, *ch-4.pdf*: MiniMax (slide 12), alpha-beta pruning (slide 18), depth cutoff and evaluation (slides 20–21), and MCTS with UCT (slides 25 and 27–29). The $K$-window score, its numerical weights, and the use of MCTS to order root moves are choices made for this Gomoku system, and specific assistance for formatting of README.md, report.md and code snippets are conducted by Codex with GPT-6 Sol Extra High.
