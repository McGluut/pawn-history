# HistoryPawn

HistoryPawn adds repetition-aware move selection to Deven Joshi’s [Pawn](https://github.com/d3xvn/pawn). It uses the same trained policy and one forward pass per move.

## How it plays

HistoryPawn remembers the last move actually played from each position. When it sees that position again and is ahead by at least one pawn in material, it skips the previous move if that move would otherwise be selected and the best other eligible move is within one policy logit. Position identity uses the piece placement, side to move, castling rights and en passant field. Move selection uses the current position, legal moves and recorded game history.

## Head-to-head

HistoryPawn scored **52.50% of game points** against the original Pawn inference baseline in 320 games with 15 seconds per side and no increment. Each of the 160 openings from Stockfish’s 8moves v3 book was played with both colors.

![HistoryPawn won 102 games to original Pawn's 86, with 132 draws. A position from one win shows HistoryPawn choosing Rd7 instead of repeating Kf3.](assets/head-to-head.png)

| Wins | Draws | Losses | Game points | Paired 95% interval |
|---:|---:|---:|---:|---:|
| 102 | 132 | 86 | 52.50% | 51.25–53.91% |

All games were independently replayed and adjudicated. The match used the first compact checkpoint and the rules documented in [the benchmark protocol](benchmarks/PROTOCOL.md). The [result file](benchmarks/pawn-head-to-head.summary.json) identifies the opening set, match configuration and checkpoint versions.

## Run locally

Run these commands with Python 3.12.

```sh
python -m pip install -r requirements.txt
python scripts/fetch_checkpoint.py
python scripts/pack_checkpoint.py
python move.py startpos --moves e2e4 e7e5
```

Supply the complete sequence of moves played from the starting position or FEN. Add `--original` to compare with the original move-selection rule using the same policy weights.

Run `python -m unittest discover -s tests -v` to check policy equality and the one-pass history rule.

The packing script removes the unused value head and packs the remaining policy checkpoint losslessly. The v2 weight file is 1,253,902 bytes, compared with 1,996,117 bytes for the full upstream checkpoint. Its decoder restored the projected checkpoint byte for byte. The v2 checks covered 121 identical policy-logit vectors and 41 repetition overrides.

## Credits and licensing

Pawn was created and trained by **Deven Joshi**. HistoryPawn uses the [pinned Pawn source](https://github.com/d3xvn/pawn/tree/35d3900d23d745c5b422c77b14170c0604181c57) and fetches the [pinned Pawn checkpoint](https://huggingface.co/d3xvn/pawn/tree/9ea0dd5fe91b95b2cb8b1cb8b7960c6a2f23a616).

The Python distribution is released under [GPL-3.0-or-later](LICENSE) and uses python-chess. Upstream Pawn code and weights retain Deven Joshi’s [MIT notice](LICENSES/Pawn-MIT.txt). See [NOTICE.md](NOTICE.md) for the source and changes.
