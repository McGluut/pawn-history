"""Reproduce the published score and interval from the archived opening pairs."""

import hashlib
import json
from pathlib import Path
import sys


BENCHMARK = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCHMARK.parent))

from match import summarize


def main():
    expected = json.loads((BENCHMARK / "pawn-head-to-head.summary.json").read_bytes())
    trace = (BENCHMARK / "pawn-head-to-head.jsonl").read_bytes()
    openings_bytes = (BENCHMARK / "openings.json").read_bytes()
    for data, key in ((trace, "trace_sha256"), (openings_bytes, "opening_source_sha256")):
        if hashlib.sha256(data).hexdigest() != expected[key]:
            raise ValueError(f"{key} does not match the published result")

    openings = json.loads(openings_bytes)
    rows = [json.loads(line) for line in trace.splitlines()]
    if len(rows) != 2 * len(openings):
        raise ValueError("Expected two games per frozen opening")
    for index, opening in enumerate(openings):
        first, second = rows[2 * index:2 * index + 2]
        if (
            first["pair"] != index or second["pair"] != index
            or first["opening"] != opening or second["opening"] != opening
            or first["a_white"] == second["a_white"]
        ):
            raise ValueError(f"Opening pair {index} does not match the frozen order and colors")

    result = summarize(rows)
    fields = (
        "games", "win", "draw", "loss", "cap", "reasons", "pairs_observed",
        "pairs_resolved", "pairs_won", "pairs_lost", "pairs_tied", "resolved", "paired_sign_p",
    )
    for field in fields:
        if result[field] != expected[field]:
            raise ValueError(f"Recomputed {field} differs from the published result")
    print(json.dumps({field: result[field] for field in fields}, indent=2))


if __name__ == "__main__":
    main()
