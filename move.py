"""Select a searchless move from a starting FEN and a record of actual moves."""

import argparse
from pathlib import Path

import chess
from history_pawn import HistoryPawn
from packed_pawn import PackedModel
from pawn.board import fen_key
from pawn_strict import Searchless


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fen", nargs="?", default="startpos")
    parser.add_argument("--moves", nargs="*", default=[], help="UCI moves actually played, in order")
    parser.add_argument("--original", action="store_true", help="Use the original Pawn selector")
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parent / "weights/v2/pawn-1m",
                        help="Path prefix for a packed checkpoint")
    args = parser.parse_args()
    model = PackedModel(args.weights)
    selector = Searchless("unused", net=model) if args.original else HistoryPawn("unused", net=model)
    board = chess.Board() if args.fen == "startpos" else chess.Board(args.fen)
    previous = {}
    for uci in args.moves:
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            parser.error(f"Illegal move in recorded history: {uci}")
        previous[fen_key(board.fen())] = move
        board.push(move)
    if not args.original:
        selector.previous.update(previous)
    move = selector.best_moves([board])[0]
    print(move.uci() if move else "(no legal move)")


if __name__ == "__main__":
    main()
