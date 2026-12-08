"""One-forward-pass Pawn with a bounded intervention on observed repetitions."""
import chess
from pawn.board import fen_key, uci_to_idx
from pawn_features import Model
from pawn_strict import Searchless

PIECE_VALUE={chess.PAWN:1,chess.KNIGHT:3,chess.BISHOP:3,chess.ROOK:5,chess.QUEEN:9}


def material(board):
    own=board.turn
    return sum(value*(len(board.pieces(piece,own))-len(board.pieces(piece,not own))) for piece,value in PIECE_VALUE.items())


class HistoryPawn:
    def __init__(self,path,net=None):
        self.model=Model(path) if net is None else net
        self.player=Searchless(path,net=self.adjust_logits,batch=1)
        self.context=None
        self.changed=0
        self.previous={}

    def reset(self):
        self.previous.clear()

    def adjust_logits(self,pieces,aux):
        scores=self.model(pieces,aux)
        if self.context is None: return scores
        board,last=self.context
        flip=not board.turn
        old_index=uci_to_idx(last.uci(),flip)
        alternatives=[m for m in board.legal_moves if m!=last and (not m.promotion or m.promotion==chess.QUEEN)]
        if not alternatives: return scores
        best=max(scores[0,uci_to_idx(m.uci(),flip)] for m in alternatives)
        old=scores[0,old_index]
        if 0 <= old-best <= 1.0:
            scores=scores.copy()
            scores[0,old_index]=float('-inf')
            self.changed+=1
        return scores

    def best_moves(self, boards):
        assert len(boards)==1
        board=boards[0]
        state=fen_key(board.fen())
        last=self.previous.get(state)
        self.context=(board,last) if last is not None and material(board)>=1 else None
        try:
            moves=self.player.best_moves(boards)
        finally:
            self.context=None
        self.previous[state]=moves[0]
        return moves
