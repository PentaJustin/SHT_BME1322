"""Human and AI Gomoku games with terminal or mouse input."""

import argparse
import importlib.util
import itertools
from pathlib import Path
import sys
import threading
from time import perf_counter

from gomoku_game import GomokuGame


_MODULE_IDS = itertools.count()
DEFAULT_AI = Path(__file__).with_name("gomoku_ai.py")


def load_ai(path, player_id, board_size, win_length):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(f"_game_ai_{next(_MODULE_IDS)}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    instance = module.GomokuAI(player_id, board_size, win_length)
    return instance, str(getattr(module, "NAME", path.stem))


def timed_ai_move(ai, board, last_opponent_move, time_limit):
    """Use the same wall-clock boundary as the provided course referee."""
    result = {}

    def worker():
        try:
            result["move"] = ai.get_move([row[:] for row in board],
                                         last_opponent_move, time_limit)
        except BaseException as exc:
            result["error"] = repr(exc)

    start = perf_counter()
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(time_limit)
    elapsed = perf_counter() - start
    if thread.is_alive():
        return None, elapsed, "timeout"
    if "error" in result:
        return None, elapsed, result["error"]
    return result.get("move"), elapsed, None


def prompt_human(game):
    while True:
        try:
            raw = input(f"Player {game.current_player} (row col, or q): ").strip()
        except EOFError:
            return None
        if raw.lower() in ("q", "quit", "exit"):
            return None
        parts = raw.split()
        try:
            move = (int(parts[0]), int(parts[1])) if len(parts) == 2 else None
        except ValueError:
            move = None
        if game.is_legal(move):
            return move
        print("Enter two zero-based coordinates for an empty cell, such as 7 7.")


def play(args):
    game = GomokuGame(args.board, args.win)
    actors = {}
    names = {1: "Human X", 2: "Human O"}
    if args.mode == "human-ai":
        ai_player = 3 - args.human_color
        path = args.ai_black if ai_player == 1 else args.ai_white
        actors[ai_player], names[ai_player] = load_ai(path, ai_player,
                                                      args.board, args.win)
    elif args.mode == "ai-ai":
        actors[1], names[1] = load_ai(args.ai_black, 1, args.board, args.win)
        actors[2], names[2] = load_ai(args.ai_white, 2, args.board, args.win)

    if args.gui:
        from gui import play_gui
        return play_gui(game, actors, names, args.time, timed_ai_move)

    show_board = not args.quiet or args.mode != "ai-ai"
    last_moves = {1: None, 2: None}
    if show_board:
        print(game.render())
    while not game.finished:
        player = game.current_player
        if player in actors:
            move, elapsed, error = timed_ai_move(
                actors[player], game.board, last_moves[3 - player], args.time
            )
            if error:
                print(f"{names[player]} forfeits: {error}; {names[3 - player]} wins")
                return 1
            if not game.is_legal(move):
                print(f"{names[player]} forfeits: illegal move {move!r}; "
                      f"{names[3 - player]} wins")
                return 1
            if show_board:
                print(f"{names[player]} -> {move} ({elapsed:.3f}s)")
        else:
            move = prompt_human(game)
            if move is None:
                print("Game stopped.")
                return 0
        game.play_move(move)
        last_moves[player] = move
        if show_board:
            print(game.render())

    if game.winner:
        print(f"{names[game.winner]} wins in {game.moves_played} moves "
              f"({args.board}x{args.board}, K={args.win}).")
    else:
        print(f"Draw after {game.moves_played} moves.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("human-human", "human-ai", "ai-ai"),
                        default="human-ai")
    parser.add_argument("--board", type=int, default=15)
    parser.add_argument("--win", type=int, default=5)
    parser.add_argument("--time", type=float, default=5.0,
                        help="AI time limit per move, in seconds")
    parser.add_argument("--human-color", type=int, choices=(1, 2), default=1)
    parser.add_argument("--ai-black", type=Path, default=DEFAULT_AI)
    parser.add_argument("--ai-white", type=Path, default=DEFAULT_AI)
    parser.add_argument("--gui", action="store_true",
                        help="open a clickable board; terminal input remains the default")
    parser.add_argument("--quiet", action="store_true",
                        help="hide boards during AI vs AI games")
    args = parser.parse_args()
    if args.board < 3 or not 3 <= args.win <= args.board:
        parser.error("expected board >= 3 and 3 <= win <= board")
    if args.time <= 0:
        parser.error("time must be positive")
    try:
        return play(args)
    except (FileNotFoundError, ImportError, AttributeError, ValueError,
            RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
