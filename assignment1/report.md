# Gomoku Game with AI

## 1. Overall design

The system plays Gomoku on an $N\times N$ board, with the first line of at least $K$ stones winning. Lines may be horizontal, vertical, or diagonal. A full board without a winning line is a draw. Human versus human, human versus AI, and AI versus AI play are available. Players can enter row and column coordinates in the terminal or use a clickable board; the mouse window also accepts typed coordinates. The game component manages turns and legal moves and checks the four line directions after each move.

The `--board` and `--win` options supply $N$ and $K$ to both the game and the AI. In AI versus AI play, each side may be loaded from a separate Python file. The AI also uses the course protocol, `GomokuAI(player_id, board_size, win_length)` and `get_move(board, last_opponent_move, time_limit)`, so it can be loaded by the referee. Coordinates are zero-based, and the AI searches on its own board copy.

## 2. AI algorithm

The main decision is made by depth-limited MiniMax with alpha-beta pruning. The AI is MAX and its opponent is MIN. A terminal win or loss receives a value beyond the heuristic score range. A nonterminal position at the depth limit receives an evaluation score. Alpha and beta carry the best bounds already found along a path, allowing branches that cannot affect the result to be skipped.

```text
value(board, depth, player, alpha, beta):
    if the last move won: return its signed terminal value
    if depth is zero: return evaluate(board, player)
    if no moves remain: return 0
    for move in ordered candidate moves:
        play move on the search board
        child = value(board, depth - 1, other player, alpha, beta)
        undo move
        update this MAX or MIN node and its alpha or beta bound
        if alpha >= beta: stop searching this node
    return the best value
```

The evaluation scans all length-$K$ windows in the four line directions. Windows containing both colors receive zero. A window with $m$ AI stones contributes $10\cdot9^m(2+e)$; an opponent window contributes $-12\cdot9^m(2+e)$, where $e$ counts empty cells immediately beyond its ends. The opponent weight slightly favors defense. The evaluation also finds distinct empty cells that would complete a $K$-line. An available immediate win is given a large bonus when that side moves next; multiple distinct winning cells receive a fork bonus because one reply may not block them all. The windows and winning-cell tests use the supplied $K$, rather than a fixed five-in-a-row pattern.

The AI first takes an immediate win or blocks a single immediate threat. Otherwise, it considers empty cells within one square of existing stones and orders them by local attack and defense scores. At most 12 root moves and 8 moves at later nodes are searched. Depth increases from one to four moves, and only a completed depth replaces the current choice. The search deadline is 78% of the allowed move time, leaving a legal fallback if an iteration is interrupted.

Before MiniMax, a short Monte Carlo tree search orders the root moves. Its selection step uses UCT, combining each branch's mean rollout reward with an exploration term for branches visited less often. Expansion adds a move, a short rollout plays the position forward, and backpropagation updates visit counts and rewards. At opponent nodes, selection favors outcomes better for the opponent. The pass uses at most 96 rollouts and at most 20% of the move time, capped at 0.35 seconds. Root moves visited more often are searched earlier by MiniMax; the completed MiniMax search still makes the final choice. The cutoff, candidate limit, and short rollouts trade completeness for speed.

## 3. Experimental evaluation

All games used a 0.5-second limit per move. Against the supplied `random_ai.py`, 20 games were played at each setting, with this AI playing black 10 times and white 10 times. The random opponent used seeds 20261008 to 20261027. Mean thinking time measures this AI's `get_move` calls.

| Board and target        | Games | Wins | Draws | Losses | Win rate | Mean time per AI move |
| ----------------------- | ----: | ---: | ----: | -----: | -------: | --------------------: |
| $9\times9$, $K=4$   |    20 |   20 |     0 |      0 |     100% |               80.8 ms |
| $15\times15$, $K=5$ |    20 |   20 |     0 |      0 |     100% |              192.1 ms |

Six self-play games used $9\times9$, $K=4$, with six different preset black opening moves near the center. The same AI controlled both colors in every game. Black won six, white won none, and there were no draws. Mean game length was 9.7 moves, and mean thinking time was 88.1 ms per AI move. No run ended through an illegal move, exception, or timeout.

For AI-versus-AI evaluation, this AI played a window-search baseline that uses depth-limited alpha-beta search and $K$-window evaluation without MCTS. Each board setting used three preset black openings near the center. Each opening was played twice, with the AIs exchanging colors. The time limit was 0.5 seconds per move. Mean game length includes the preset opening; mean thinking time counts only moves chosen by an AI.

| Board and target | Games | MCTS wins (black/white) | Window-search wins (black/white) | Draws | Mean game length | Mean thinking time per move (MCTS / window-search) |
|---|---:|---:|---:|---:|---:|---:|
| $9\times9$, $K=4$ | 6 | 3 (3/0) | 3 (3/0) | 0 | 10.3 moves | 93.8 / 11.4 ms |
| $15\times15$, $K=5$ | 6 | 5 (2/3) | 1 (0/1) | 0 | 28.0 moves | 241.3 / 41.9 ms |

The $9\times9$ openings were $(4,4)$, $(3,4)$, and $(4,3)$; the $15\times15$ openings were $(7,7)$, $(6,7)$, and $(7,6)$. No game ended through an illegal move, exception, or timeout.

## 4. Discussion and reflection

On the $9\times9$ board, every winner played black. Window-search won all three games in which it had the preset first move, while MCTS won all three when the colors were reversed. These games ended after only 9 to 11 moves: with $K=4$, a short line can become an immediate threat quickly. The window-search AI already checks direct wins and blocks and scores nearby $K$-cell windows, so it can handle these local decisions with little search time. Its wins here are more closely associated with moving first than with the absence of MCTS.

On the $15\times15$ board with $K=5$, games lasted longer and the MCTS AI won with either color. There are more possible developing lines, so ordering candidate moves using short rollouts may help the subsequent alpha-beta search spend its time on useful branches. The MCTS version also evaluates distinct winning cells and forks and searches one depth further than window-search. These differences may contribute to the five wins and cannot be separated by this comparison. MCTS only orders root moves; the completed MiniMax search still selects the move.

The MCTS AI took more time per move in both settings. On the smaller board, the extra rollout time gave no measured advantage over the three chosen openings, and short simulations may give noisy guidance when a forced tactical sequence is nearby. On the larger board, the added computation was associated with more wins in this six-game test. The color split and small number of games limit conclusions about general playing strength.
