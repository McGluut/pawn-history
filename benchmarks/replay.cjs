const fs = require('node:fs');
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const { Chess } = require('chess.js');

function play(chess, uci) {
  const move = {from: uci.slice(0,2), to: uci.slice(2,4)};
  if (uci[4]) move.promotion = uci[4];
  assert(chess.move(move), uci);
}
function availableClaim(chess, currentPredicate) {
  if (currentPredicate()) return true;
  // In the referee only: FIDE permits announcing a legal move when claiming a draw.
  for (const move of chess.moves({verbose:true})) {
    chess.move({from:move.from,to:move.to,promotion:move.promotion});
    const claim = currentPredicate();
    chess.undo();
    if (claim) return true;
  }
  return false;
}
for (const path of process.argv.slice(2)) {
  const trace = fs.readFileSync(path);
  const rows = trace.toString('utf8').trim().split('\n').map(JSON.parse);
  const summary = JSON.parse(fs.readFileSync(path.replace(/\.jsonl$/,'.summary.json'),'utf8'));
  const hash = crypto.createHash('sha256').update(trace).digest('hex');
  assert.equal(summary.trace_sha256,hash);
  assert.equal(summary.games,rows.length);
  const counts = {win:0,loss:0,draw:0,cap:0};
  const pairs = new Map();
  let sameLines=0;
  for (const row of rows) {
    const chess = new Chess();
    for (const uci of row.opening.uci.split(' ')) play(chess,uci);
    assert.equal(chess.fen().split(' ').slice(0,4).join(' '),row.opening.position);
    for (const uci of row.moves) play(chess,uci);
    let score=null;
    switch (row.reason) {
      case 'CHECKMATE': assert(chess.isCheckmate()); score=Number((chess.turn()==='b')===row.a_white); break;
      case 'STALEMATE': assert(chess.isStalemate()); score=.5; break;
      case 'INSUFFICIENT_MATERIAL': assert(chess.isInsufficientMaterial()); score=.5; break;
      case 'THREEFOLD_REPETITION': assert(availableClaim(chess,()=>chess.isThreefoldRepetition())); score=.5; break;
      case 'FIFTY_MOVES': assert(availableClaim(chess,()=>chess.isDrawByFiftyMoves())); score=.5; break;
      case 'FIVEFOLD_REPETITION': assert(chess.isThreefoldRepetition()); score=.5; break;
      case 'SEVENTYFIVE_MOVES': assert(Number(chess.fen().split(' ')[4])>=150); score=.5; break;
      case 'FLAG': {
        const ms = row.flag===row.a_white ? row.a_ms : row.b_ms;
        assert(ms.reduce((a,b)=>a+b,0)>=summary.clock*1000); score=Number(row.flag!==row.a_white); break;
      }
      case 'CAP': assert.equal(row.moves.length,row.ply_cap ?? summary.ply_cap ?? 240); break;
      default: throw Error('Unknown outcome '+row.reason);
    }
    assert.equal(score,row.score);
    counts[score===1?'win':score===0?'loss':score===.5?'draw':'cap']++;
    if (pairs.has(row.pair)) {
      const first=pairs.get(row.pair);
      assert.notEqual(first.a_white,row.a_white);
      assert.equal(first.opening.position,row.opening.position);
      sameLines+=Number(first.moves.join(' ')===row.moves.join(' '));
      pairs.delete(row.pair);
    } else pairs.set(row.pair,row);
  }
  assert.equal(pairs.size,0);
  for (const name of Object.keys(counts)) assert.equal(counts[name],summary[name]);
  console.log(JSON.stringify({trace:path,sha256:hash,gamesChecked:rows.length,sameLines,referee:'chess.js 1.4.0',counts}));
}
