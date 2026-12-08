import json
from pathlib import Path
import unittest
from unittest.mock import patch

import chess
import numpy as np

from history_pawn import HistoryPawn
from packed_pawn import PackedModel
from pawn.board import encode_fen, fen_key
from pawn_features import Model


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "weights/upstream/pawn-1m"


class HistoryPawnTests(unittest.TestCase):
    def test_packed_policy_matches_original_logits(self):
        full = Model(UPSTREAM)
        packed = PackedModel(ROOT / "weights/v2/pawn-1m")
        openings = json.loads((ROOT / "benchmarks/openings.json").read_bytes())
        encodings = [encode_fen(row["position"]) for row in openings]
        for offset in range(0, len(encodings), 8):
            batch = encodings[offset:offset + 8]
            inputs = np.array([row[0] for row in batch]), np.array([row[1:3] for row in batch])
            np.testing.assert_array_equal(full(*inputs).view("u4"), packed(*inputs).view("u4"))

    def test_repeat_uses_one_forward_pass_and_no_successors(self):
        # A recorded reroute in the second opening of the released head-to-head.
        board = chess.Board("8/R5pk/5p2/8/2r5/4B1K1/5P2/8 w - - 14 55")
        model = PackedModel(ROOT / "weights/v2/pawn-1m")
        calls = []

        def observed_forward(pieces, aux):
            calls.append(len(pieces))
            return model(pieces, aux)

        player = HistoryPawn(None, net=observed_forward)
        player.previous[fen_key(board.fen())] = chess.Move.from_uci("g3f3")
        with (patch.object(chess.Board, "push", side_effect=AssertionError("successor move")),
              patch.object(chess.Board, "copy", side_effect=AssertionError("successor copy"))):
            self.assertEqual(player.best_moves([board])[0].uci(), "a7d7")
            self.assertEqual(calls, [1])
            self.assertEqual(player.changed, 1)
            player.reset()
            self.assertEqual(player.best_moves([board])[0].uci(), "g3f3")
            self.assertEqual(calls, [1, 1])


if __name__ == "__main__":
    unittest.main()
