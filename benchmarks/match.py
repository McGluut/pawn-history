import collections
import random
import statistics
import time

import chess
from scipy.stats import binomtest

from pawn.board import fen_key


def start_board(record):
    board=chess.Board()
    for move in record['uci'].split(): board.push_uci(move)
    assert fen_key(board.fen())==record['position']
    return board


def play(agents, opening, a_white, clock):
    board=start_board(opening)
    remaining={True:clock*1000.0,False:clock*1000.0}
    elapsed={True:[],False:[]}
    moves=[]
    result=board.outcome(claim_draw=True)
    flag=None
    for _ in range(240):
        if result is not None: break
        color=board.turn
        agent=agents[0 if color==a_white else 1]
        start=time.perf_counter_ns()
        move=agent.best_moves([board])[0]
        dt=(time.perf_counter_ns()-start)/1e6
        elapsed[color].append(dt)
        remaining[color]-=dt
        if remaining[color]<=0:
            flag=color
            break
        assert move in board.legal_moves
        board.push(move)
        moves.append(move.uci())
        result=board.outcome(claim_draw=True)
    if result:
        reason=result.termination.name
        score=.5 if result.winner is None else float(result.winner==a_white)
    elif flag is not None:
        reason='FLAG'; score=float(flag!=a_white)
    else:
        reason='CAP'; score=None
    return {'a_white':a_white,'opening':opening,'score':score,'reason':reason,'flag':flag,'moves':moves,'a_ms':elapsed[a_white],'b_ms':elapsed[not a_white]}


def summarize(rows):
    counts=collections.Counter(r['score'] for r in rows)
    pairs=[]
    pessimistic=[]
    optimistic=[]
    for start in range(0,len(rows)-1,2):
        p=rows[start:start+2]
        assert p[0]['pair']==p[1]['pair'] and p[0]['a_white']!=p[1]['a_white']
        a,b=[r['score'] for r in p]
        if a is not None and b is not None: pairs.append((a+b)/2)
        pessimistic.append(((0 if a is None else a)+(0 if b is None else b))/2)
        optimistic.append(((1 if a is None else a)+(1 if b is None else b))/2)
    def band(seq):
        if not seq: return None
        rng=random.Random(631177)
        sample=sorted(statistics.mean(rng.choices(seq,k=len(seq))) for _ in range(8000))
        return {'observed':statistics.mean(seq),'one_sided_95_lower':sample[400],'two_sided_95':[sample[200],sample[7800]]}
    win=sum(p>.5 for p in pairs); lose=sum(p<.5 for p in pairs)
    a_times = [ms for row in rows for ms in row.get('a_ms', ())]
    b_times = [ms for row in rows for ms in row.get('b_ms', ())]
    return dict(games=len(rows),win=counts[1.],draw=counts[.5],loss=counts[0.],cap=counts[None],pairs_observed=len(pessimistic),pairs_resolved=len(pairs),pairs_won=win,pairs_lost=lose,pairs_tied=len(pairs)-win-lose,
        paired_sign_p=binomtest(win,win+lose,p=.5,alternative='greater').pvalue if win+lose else 1.0,
        resolved=band(pairs),pessimistic=band(pessimistic),optimistic=band(optimistic),
        reasons=dict(collections.Counter(r['reason'] for r in rows)),
        a_median_ms=statistics.median(a_times) if a_times else None,
        b_median_ms=statistics.median(b_times) if b_times else None)
