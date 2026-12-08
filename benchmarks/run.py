"""Run HistoryPawn and the original Pawn selector on both colors of each opening."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import chess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from history_pawn import HistoryPawn
from packed_pawn import PackedModel
from pawn_strict import Searchless
from match import play, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, choices=(1, 2), default=1)
    parser.add_argument("--pairs", type=int, default=160)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/run-match.jsonl")
    args = parser.parse_args()
    fixture = (ROOT / "benchmarks/openings.json").read_bytes()
    if hashlib.sha256(fixture).hexdigest() != "5a4b819e5c067792ebb4d6c7c68811c4c2275b49b811660c86527534eff05158":
        raise ValueError("Unexpected opening fixture")
    book = json.loads(fixture)
    if not 1 <= args.pairs <= len(book):
        parser.error(f"--pairs must be between 1 and {len(book)}")
    if args.output.suffix != ".jsonl":
        parser.error("--output must end in .jsonl")

    candidate = HistoryPawn(None, net=PackedModel(ROOT / f"weights/v{args.version}/pawn-1m"))
    baseline = Searchless(ROOT / "weights/upstream/pawn-1m", batch=1)
    for engine in (candidate, baseline):
        engine.best_moves([chess.Board()])

    clock = 15
    rows = []
    with args.output.open("x", encoding="utf-8", newline="\n") as trace:
        for index, opening in enumerate(book[:args.pairs]):
            for white in ((True, False) if index % 2 == 0 else (False, True)):
                candidate.reset()
                before = candidate.changed
                row = play((candidate, baseline), opening, white, clock)
                row.update(pair=index, reroutes=candidate.changed - before)
                rows.append(row)
                trace.write(json.dumps(row, separators=(",", ":")) + "\n")
            trace.flush()
            if index == 0 or (index + 1) % 10 == 0 or index + 1 == args.pairs:
                print(f"{index + 1}/{args.pairs} pairs completed", flush=True)

    result = summarize(rows) | {
        "clock": clock,
        "package_version": args.version,
        "trace_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{result['games']} games: {result['win']} W / {result['draw']} D / {result['loss']} L, {result['cap']} unresolved")


if __name__ == "__main__":
    main()
