"""Mouse interface for the configurable Gomoku game."""

from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import ttk


class GomokuWindow:
    def __init__(self, game, actors, names, time_limit, timed_ai_move, root=None):
        self.game = game
        self.actors = actors
        self.names = names
        self.time_limit = time_limit
        self.timed_ai_move = timed_ai_move
        self.root = root if root is not None else tk.Tk()
        self.root.title(f"Gomoku - {game.board_size}x{game.board_size}, K={game.win_length}")
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.cell = min(38, max(22,
                                (self.root.winfo_screenheight() - 230)
                                // game.board_size))
        self.margin = 32
        self.last_moves = {1: None, 2: None}
        self.latest_move = None
        self.pending = Queue()
        self.waiting = False
        self.ended = False
        self.closed = False
        self.return_code = 0

        frame = ttk.Frame(self.root, padding=12)
        frame.pack()
        ttk.Label(frame, text=f"Black: {names[1]}     White: {names[2]}").pack(
            anchor="w", pady=(0, 6)
        )

        size = 2 * self.margin + game.board_size * self.cell
        self.canvas = tk.Canvas(frame, width=size, height=size,
                                background="#e3bd7c", highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_click)

        self.status = tk.StringVar()
        self.last_move_text = tk.StringVar(value="Last move: none")
        ttk.Label(frame, textvariable=self.status).pack(anchor="w", pady=(8, 2))
        ttk.Label(frame, textvariable=self.last_move_text).pack(anchor="w", pady=(0, 8))

        controls = ttk.Frame(frame)
        controls.pack(fill="x")
        ttk.Label(controls, text="Row col:").pack(side="left")
        self.entry = ttk.Entry(controls, width=12)
        self.entry.pack(side="left", padx=(6, 4))
        self.entry.bind("<Return>", self.on_enter)
        self.play_button = ttk.Button(controls, text="Play", command=self.on_enter)
        self.play_button.pack(side="left")
        ttk.Button(controls, text="Quit", command=self.close).pack(side="right")

        self.draw()
        self.root.after(0, self.advance)

    def draw(self):
        self.canvas.delete("all")
        n, cell, margin = self.game.board_size, self.cell, self.margin
        end = margin + n * cell
        for i in range(n + 1):
            position = margin + i * cell
            self.canvas.create_line(margin, position, end, position,
                                    fill="#725537")
            self.canvas.create_line(position, margin, position, end,
                                    fill="#725537")
        for i in range(n):
            middle = margin + (i + 0.5) * cell
            self.canvas.create_text(middle, margin / 2, text=str(i))
            self.canvas.create_text(margin / 2, middle, text=str(i))
        for row, values in enumerate(self.game.board):
            for col, player in enumerate(values):
                if player == 0:
                    continue
                x = margin + (col + 0.5) * cell
                y = margin + (row + 0.5) * cell
                radius = cell * 0.38
                self.canvas.create_oval(x - radius, y - radius,
                                        x + radius, y + radius,
                                        fill="#202328" if player == 1 else "#f8f5ec",
                                        outline="#202328")
        if self.latest_move is not None:
            row, col = self.latest_move
            x = margin + (col + 0.5) * cell
            y = margin + (row + 0.5) * cell
            self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3,
                                    fill="#c94436", outline="")

    def on_click(self, event):
        row = (event.y - self.margin) // self.cell
        col = (event.x - self.margin) // self.cell
        if 0 <= row < self.game.board_size and 0 <= col < self.game.board_size:
            self.human_move((row, col))

    def on_enter(self, event=None):
        raw = self.entry.get().strip()
        if raw.lower() in ("q", "quit", "exit"):
            self.close()
            return
        parts = raw.split()
        try:
            move = (int(parts[0]), int(parts[1])) if len(parts) == 2 else None
        except ValueError:
            move = None
        if move is None:
            self.status.set("Enter row and column, for example 7 7.")
            return
        self.human_move(move)

    def human_move(self, move):
        if self.closed or self.ended or self.waiting:
            return
        player = self.game.current_player
        if player in self.actors:
            return
        if not self.game.is_legal(move):
            self.status.set("Choose an empty square on the board.")
            return
        self.entry.delete(0, tk.END)
        self.apply_move(move)
        self.advance()

    def apply_move(self, move, elapsed=None):
        player = self.game.current_player
        self.game.play_move(move)
        self.last_moves[player] = move
        self.latest_move = move
        timing = f" ({elapsed:.3f}s)" if elapsed is not None else ""
        self.last_move_text.set(f"Last move: {self.names[player]} -> {move}{timing}")
        self.draw()

    def advance(self):
        if self.closed or self.ended:
            return
        if self.game.finished:
            self.ended = True
            self.entry.configure(state="disabled")
            self.play_button.configure(state="disabled")
            if self.game.winner:
                self.status.set(f"{self.names[self.game.winner]} wins in "
                                f"{self.game.moves_played} moves.")
            else:
                self.status.set(f"Draw after {self.game.moves_played} moves.")
            return
        player = self.game.current_player
        if player not in self.actors:
            self.entry.configure(state="normal")
            self.play_button.configure(state="normal")
            self.status.set(f"{self.names[player]}: click an empty square or enter row col.")
            self.entry.focus_set()
            return
        self.waiting = True
        self.entry.configure(state="disabled")
        self.play_button.configure(state="disabled")
        self.status.set(f"{self.names[player]} is thinking...")
        board = [row[:] for row in self.game.board]
        last_move = self.last_moves[3 - player]
        ai = self.actors[player]

        def worker():
            result = self.timed_ai_move(ai, board, last_move, self.time_limit)
            self.pending.put(result)

        Thread(target=worker, daemon=True).start()
        self.root.after(30, self.poll_ai)

    def poll_ai(self):
        if self.closed:
            return
        try:
            move, elapsed, error = self.pending.get_nowait()
        except Empty:
            self.root.after(30, self.poll_ai)
            return
        self.waiting = False
        player = self.game.current_player
        if error or not self.game.is_legal(move):
            reason = error if error else f"illegal move {move!r}"
            self.ended = True
            self.return_code = 1
            self.status.set(f"{self.names[player]} forfeits: {reason}; "
                            f"{self.names[3 - player]} wins.")
            return
        self.apply_move(move, elapsed)
        self.advance()

    def close(self):
        self.closed = True
        self.root.destroy()

    def run(self):
        self.root.mainloop()
        return self.return_code


def play_gui(game, actors, names, time_limit, timed_ai_move):
    try:
        window = GomokuWindow(game, actors, names, time_limit, timed_ai_move)
    except tk.TclError as exc:
        raise RuntimeError("mouse window unavailable; run without --gui for terminal input") from exc
    return window.run()
