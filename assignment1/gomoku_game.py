"""Rules and board display for a configurable Gomoku game."""


DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))
MARKS = {0: ".", 1: "X", 2: "O"}


class GomokuGame:
    def __init__(self, board_size=15, win_length=5):
        if board_size < 3 or not 3 <= win_length <= board_size:
            raise ValueError("expected board_size >= 3 and 3 <= win_length <= board_size")
        self.board_size = board_size
        self.win_length = win_length
        self.board = [[0] * board_size for _ in range(board_size)]
        self.current_player = 1
        self.moves_played = 0
        self.finished = False
        self.winner = 0  # 0 also means a completed draw when finished is true.

    def is_legal(self, move):
        if not isinstance(move, tuple) or len(move) != 2:
            return False
        r, c = move
        if type(r) is not int or type(c) is not int:
            return False
        n = self.board_size
        return 0 <= r < n and 0 <= c < n and self.board[r][c] == 0

    def _has_k(self, r, c, player):
        n = self.board_size
        for dr, dc in DIRECTIONS:
            count = 1
            for sign in (-1, 1):
                rr, cc = r + sign * dr, c + sign * dc
                while 0 <= rr < n and 0 <= cc < n and self.board[rr][cc] == player:
                    count += 1
                    rr += sign * dr
                    cc += sign * dc
            if count >= self.win_length:
                return True
        return False

    def play_move(self, move):
        """Apply one legal move and return the winner (0 while ongoing/draw)."""
        if self.finished:
            raise ValueError("game has finished")
        if not self.is_legal(move):
            raise ValueError(f"illegal move: {move!r}")
        r, c = move
        player = self.current_player
        self.board[r][c] = player
        self.moves_played += 1
        if self._has_k(r, c, player):
            self.finished = True
            self.winner = player
        elif self.moves_played == self.board_size**2:
            self.finished = True
        else:
            self.current_player = 3 - player
        return self.winner

    def render(self):
        n = self.board_size
        lines = ["    " + " ".join(f"{c:>2}" for c in range(n))]
        for r, row in enumerate(self.board):
            lines.append(f"{r:>3} " + " ".join(f"{MARKS[value]:>2}" for value in row))
        return "\n".join(lines)
