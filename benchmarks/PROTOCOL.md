# Head-to-head protocol

The original match used a verified NumPy port of the pinned Pawn inference as the baseline, with the original full checkpoint and legal-policy argmax. HistoryPawn used the same policy tensors in the v1 compact checkpoint and applied the history rule. Both sides used the upstream queen-only promotion policy.

Each of 160 opening lines was used twice with colors swapped. The 16-ply openings come from Stockfish’s 8moves v3 book at [revision 37751b08](https://github.com/official-stockfish/books/tree/37751b08db745aa02babfa74056dd1168b9da803) under CC0. The archive SHA-256 is `7e1e9dd118b4bb97d8a8b5b8a790c86e21f8509d59a27d2883767d94477be02e`. [The frozen selection](openings.json) preserves the exact order. It includes 32 positions in each ECO group A through E.

Each player had 15 seconds of cumulative move computation, with zero increment and a 240-ply cap after the opening. The referee checked `board.outcome(claim_draw=True)`, including available intended-move claims, before the next turn. Claim checks were outside both selectors. No game flagged or reached the cap in the published match.

A win counts as one point and a draw as half a point. For the interval, average the two scores in each opening pair and keep pair order as archived. Python's `random.Random(631177).choices` draws 8,000 samples of 160 pair scores with replacement. Take the means and sort them. The 95% interval uses zero-based indices 200 and 7800. Keeping the same order gives the same finite seeded result. A score histogram alone retains the bootstrap distribution but can change the endpoints of that seeded computation. Results, pinned checkpoints and the released move trace digest are in [the summary](pawn-head-to-head.summary.json).

## Verify the archived games

With Node.js and npm, run the following from the repository root. The trace contains the opening, colors, move sequence, final reason and score for each game. The independent replayer uses chess.js to verify the moves and terminal results and check that all pairs have both colors.

```sh
npm ci --prefix benchmarks
node benchmarks/replay.cjs benchmarks/pawn-head-to-head.jsonl
```

With the project's Python dependencies installed, reproduce the score, pairing and interval without fetching model weights.

```sh
python benchmarks/verify_score.py
```

## Generate new games on the same opening set

Set up the Python environment and download upstream weights as described in the README. Use the original v1 packing for an exact match to the archived setup, or pass `--version 2` to use the smaller package. Use `--pairs 1` for a two-game smoke run. The time control is measured locally.

```sh
python scripts/pack_checkpoint.py --version 1
python benchmarks/run.py
node benchmarks/replay.cjs benchmarks/run-match.jsonl
```
