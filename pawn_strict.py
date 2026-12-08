"""Pawn inference: one model evaluation per board, then mask and argmax."""
import chess
import numpy as np
from pawn.board import encode_fen,uci_to_idx
from pawn_features import Model

class Searchless:
    def __init__(self,path,net=None,batch=128):
        self.model=net if net is not None else Model(path)
        self.batch=batch
        self.hits=dict(positions=0,mate1=0,mate2=0,probes=0)
    def best_moves(self, boards):
        moves=[]
        for i in range(0,len(boards),self.batch):
            bs=boards[i:i+self.batch]
            enc=[encode_fen(b.fen()) for b in bs]
            pred=self.model(np.array([x[0] for x in enc]),np.array([x[1:3] for x in enc]))
            self.hits['positions']+=len(bs)
            for b,logits,(_,_,_,flip) in zip(bs,pred,enc,strict=True):
                legal=(m for m in b.legal_moves if not m.promotion or m.promotion==chess.QUEEN)
                moves.append(max(legal,key=lambda m:float(logits[uci_to_idx(m.uci(),flip)]),default=None))
        return moves
