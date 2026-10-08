"""gomoku_ai.py: Gomoku AI using iterative deepening alpha-beta search and MCTS move ordering.

"""

from math import log, sqrt
from random import Random
from time import perf_counter


NAME = "advanced-search"
DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))
WIN_SCORE = 10**24
THREAT_SCORE = 10**20


class SearchTimeout(Exception):
    """Stop an incomplete search iteration and keep the last legal move."""
    # temp


class _MCTSNode:
    def __init__(self, player_to_move, parent=None, move=None):
        self.player_to_move = player_to_move
        self.parent = parent
        self.move = move
        self.children = []
        self.untried = None
        self.visits = 0
        self.reward = 0.0  # Always measured from the root AI's perspective.


class GomokuAI:
    def __init__(self, player_id: int, board_size: int, win_length: int):
        if player_id not in (1, 2):
            raise ValueError("player_id must be 1 or 2")
        if board_size < 3 or not 3 <= win_length <= board_size:
            raise ValueError("expected board_size >= 3 and 3 <= win_length <= board_size")
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length
        self.opponent = 3 - player_id
        self._deadline = float("inf")
        self._windows = self._build_windows()

    def _build_windows(self):
        """Precompute every K-cell line and its two outside cells, if present."""
        n, k = self.board_size, self.win_length
        windows = []
        for dr, dc in DIRECTIONS:
            for r in range(n):
                for c in range(n):
                    end_r, end_c = r + (k - 1) * dr, c + (k - 1) * dc
                    if not (0 <= end_r < n and 0 <= end_c < n):
                        continue
                    cells = tuple((r + i * dr, c + i * dc) for i in range(k))
                    outside = tuple(
                        (rr, cc)
                        for rr, cc in ((r - dr, c - dc), (end_r + dr, end_c + dc))
                        if 0 <= rr < n and 0 <= cc < n
                    )
                    windows.append((cells, outside))
        return tuple(windows)

    def _check_time(self):
        if perf_counter() >= self._deadline:
            raise SearchTimeout

    def _has_k(self, board, move, player):
        r, c = move
        n = self.board_size
        for dr, dc in DIRECTIONS:
            count = 1
            for sign in (-1, 1):
                rr, cc = r + sign * dr, c + sign * dc
                while 0 <= rr < n and 0 <= cc < n and board[rr][cc] == player:
                    count += 1
                    rr += sign * dr
                    cc += sign * dc
            if count >= self.win_length:
                return True
        return False

    def _candidate_cells(self, board):
        """Consider empty cells next to a stone; center on an empty board."""
        n = self.board_size
        occupied = [(r, c) for r in range(n) for c in range(n) if board[r][c]]
        if not occupied:
            return [(n // 2, n // 2)]
        cells = set()
        for r, c in occupied:
            for rr in range(max(0, r - 1), min(n, r + 2)):
                for cc in range(max(0, c - 1), min(n, c + 2)):
                    if board[rr][cc] == 0:
                        cells.add((rr, cc))
        center = n // 2
        return sorted(cells, key=lambda move: (
            abs(move[0] - center) + abs(move[1] - center), move
        ))

    def _would_win(self, board, move, player):
        r, c = move
        board[r][c] = player
        try:
            return self._has_k(board, move, player)
        finally:
            board[r][c] = 0

    def _local_score(self, board, move, player):
        """Cheap ordering score for a proposed move, independent of fixed K."""
        r, c = move
        n = self.board_size
        board[r][c] = player
        try:
            total = 0
            for dr, dc in DIRECTIONS:
                run = 1
                open_ends = 0
                for sign in (-1, 1):
                    rr, cc = r + sign * dr, c + sign * dc
                    while 0 <= rr < n and 0 <= cc < n and board[rr][cc] == player:
                        run += 1
                        rr += sign * dr
                        cc += sign * dc
                    if 0 <= rr < n and 0 <= cc < n and board[rr][cc] == 0:
                        open_ends += 1
                total += (8 ** min(run, self.win_length)) * (2 + open_ends)
            return total
        finally:
            board[r][c] = 0

    def _ordered_moves(self, board, player, cells, limit):
        center = self.board_size // 2
        scored = []
        for move in cells:
            self._check_time()
            attack = self._local_score(board, move, player)
            defense = self._local_score(board, move, 3 - player)
            priority = max(10 * attack, 11 * defense)
            distance = abs(move[0] - center) + abs(move[1] - center)
            scored.append((-priority, distance, move))
        scored.sort()
        return [move for _, _, move in scored[:limit]]

    def _evaluate(self, board, player_to_move):
        """Score K-cell windows and distinct one-move winning threats."""
        score = 0
        my_wins, their_wins = set(), set()
        for index, (cells, outside) in enumerate(self._windows):
            if index % 64 == 0:
                self._check_time()
            mine = theirs = 0
            empty_cell = None
            for r, c in cells:
                value = board[r][c]
                mine += value == self.player_id
                theirs += value == self.opponent
                if value == 0:
                    empty_cell = (r, c)
            if mine and theirs:
                continue
            if not mine and not theirs:
                continue
            open_ends = sum(board[r][c] == 0 for r, c in outside)
            if mine:
                score += 10 * (9**mine) * (2 + open_ends)
                if mine == self.win_length - 1:
                    my_wins.add(empty_cell)
            else:
                score -= 12 * (9**theirs) * (2 + open_ends)
                if theirs == self.win_length - 1:
                    their_wins.add(empty_cell)
        # A side to move can take an immediate win. Multiple different winning
        # cells also indicate a fork that a single block cannot remove.
        if player_to_move == self.player_id and my_wins:
            return THREAT_SCORE + score
        if player_to_move == self.opponent and their_wins:
            return -THREAT_SCORE + score
        score += 10**14 * (max(0, len(my_wins) - 1)
                            - max(0, len(their_wins) - 1))
        return score

    def _board_seed(self, board):
        seed = self.board_size * 257 + self.win_length * 17 + self.player_id
        for r, row in enumerate(board):
            for c, value in enumerate(row):
                seed = (seed * 131 + value * (r * self.board_size + c + 1)) & 0xFFFFFFFF
        return seed

    def _uct_child(self, node):
        """Choose a child for the player whose turn it is at this node."""
        def priority(child):
            if child.visits == 0:
                return float("inf")
            mean = child.reward / child.visits
            if node.player_to_move == self.opponent:
                mean = 1.0 - mean
            exploration = 1.2 * sqrt(log(node.visits + 1) / child.visits)
            return mean + exploration

        return max(node.children, key=priority)

    def _rollout(self, board, player, last_move, last_player, rng, end_time):
        """Simulate a short game; return a reward in [0, 1] for this AI."""
        for _ in range(max(2 * self.board_size, self.win_length + 2)):
            if last_move is not None and self._has_k(board, last_move, last_player):
                return 1.0 if last_player == self.player_id else 0.0
            if perf_counter() >= end_time:
                return None
            cells = self._candidate_cells(board)
            if not cells:
                return 0.5
            winning = next((move for move in cells
                            if self._would_win(board, move, player)), None)
            if winning is not None:
                move = winning
            else:
                blocking = [move for move in cells
                            if self._would_win(board, move, 3 - player)]
                move = rng.choice(blocking or cells)
            board[move[0]][move[1]] = player
            last_move, last_player = move, player
            player = 3 - player
        if last_move is not None and self._has_k(board, last_move, last_player):
            return 1.0 if last_player == self.player_id else 0.0
        score = self._evaluate(board, player)
        return 0.5 + 0.5 * score / (abs(score) + 10000)

    def _mcts_order(self, board, moves, time_limit):
        """Use bounded MCTS with UCT to order root moves for alpha-beta."""
        if len(moves) < 2 or time_limit < 0.1:
            return moves
        end_time = min(self._deadline, perf_counter() + min(0.35, 0.2 * time_limit))
        root = _MCTSNode(self.player_id)
        rng = Random(self._board_seed(board))
        completed = 0
        while completed < 96 and perf_counter() < end_time:
            work = [row[:] for row in board]
            node = root
            last_move = last_player = None
            terminal = None
            while True:
                if last_move is not None and self._has_k(work, last_move, last_player):
                    terminal = 1.0 if last_player == self.player_id else 0.0
                    break
                cells = self._candidate_cells(work)
                if not cells:
                    terminal = 0.5
                    break
                if node.untried is None:
                    node.untried = list(moves) if node is root else self._ordered_moves(
                        work, node.player_to_move, cells, limit=6
                    )
                if node.untried:
                    move = node.untried.pop(0)
                    player = node.player_to_move
                    child = _MCTSNode(3 - player, parent=node, move=move)
                    node.children.append(child)
                    work[move[0]][move[1]] = player
                    node = child
                    last_move, last_player = move, player
                    break
                if not node.children:
                    terminal = 0.5
                    break
                child = self._uct_child(node)
                player = node.player_to_move
                move = child.move
                work[move[0]][move[1]] = player
                node = child
                last_move, last_player = move, player
            reward = terminal if terminal is not None else self._rollout(
                work, node.player_to_move, last_move, last_player, rng, end_time
            )
            if reward is None:
                break
            while node is not None:
                node.visits += 1
                node.reward += reward
                node = node.parent
            completed += 1
        ranked = sorted(root.children, key=lambda child: (
            -child.visits,
            -child.reward / child.visits if child.visits else 0,
            moves.index(child.move),
        ))
        ordered = [child.move for child in ranked]
        ordered.extend(move for move in moves if move not in ordered)
        return ordered

    def _alphabeta(self, board, depth, alpha, beta, player, last_move, ply):
        self._check_time()
        last_player = 3 - player
        if self._has_k(board, last_move, last_player):
            return (WIN_SCORE - ply) if last_player == self.player_id else (-WIN_SCORE + ply)
        if depth == 0:
            return self._evaluate(board, player)
        cells = self._candidate_cells(board)
        if not cells:
            return 0
        moves = self._ordered_moves(board, player, cells, limit=8)
        if player == self.player_id:
            best = -WIN_SCORE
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
            return best
        best = WIN_SCORE
        for r, c in moves:
            board[r][c] = player
            try:
                value = self._alphabeta(board, depth - 1, alpha, beta,
                                        3 - player, (r, c), ply + 1)
            finally:
                board[r][c] = 0
            best = min(best, value)
            beta = min(beta, best)
            if alpha >= beta:
                break
        return best

    def _search_root(self, board, moves, depth):
        best_move = moves[0]
        best_value = -WIN_SCORE
        alpha, beta = -WIN_SCORE, WIN_SCORE
        for r, c in moves:
            self._check_time()
            board[r][c] = self.player_id
            try:
                value = self._alphabeta(board, depth - 1, alpha, beta,
                                        self.opponent, (r, c), 1)
            finally:
                board[r][c] = 0
            if value > best_value:
                best_value, best_move = value, (r, c)
            alpha = max(alpha, best_value)
        return best_move, best_value

    def get_move(self, board, last_opponent_move, time_limit):
        """Return a legal (row, col) tuple without changing the input board."""
        # The protocol allows us to keep state, but the board is the authority.
        del last_opponent_move
        work = [row[:] for row in board]
        empties = [(r, c) for r in range(self.board_size)
                   for c in range(self.board_size) if work[r][c] == 0]
        if not empties:
            raise ValueError("no legal moves remain")
        center = self.board_size // 2
        fallback = min(empties, key=lambda move: (
            abs(move[0] - center) + abs(move[1] - center), move
        ))
        if len(empties) == self.board_size * self.board_size or time_limit <= 0:
            return fallback

        self._deadline = perf_counter() + 0.78 * time_limit
        best_move = fallback
        try:
            cells = self._candidate_cells(work)
            for move in cells:
                self._check_time()
                if self._would_win(work, move, self.player_id):
                    return move
            threats = []
            for move in cells:
                self._check_time()
                if self._would_win(work, move, self.opponent):
                    threats.append(move)
            if len(threats) == 1:
                return threats[0]
            if threats:
                cells = threats
            moves = self._ordered_moves(work, self.player_id, cells, limit=12)
            if not moves:
                return fallback
            moves = self._mcts_order(work, moves, time_limit)
            best_move = moves[0]
            for depth in range(1, 5):
                move, _ = self._search_root(work, moves, depth)
                best_move = move
                moves.remove(move)
                moves.insert(0, move)
        except SearchTimeout:
            pass
        return best_move
