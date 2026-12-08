# Credits and licensing

The HistoryPawn Python distribution is licensed under GPL-3.0-or-later. See [LICENSE](LICENSE).

Pawn was created and trained by Deven Joshi. The upstream board encoder in `pawn/board.py` and Pawn material adapted in the NumPy inference and move-selection path come from [Pawn on GitHub](https://github.com/d3xvn/pawn/tree/35d3900d23d745c5b422c77b14170c0604181c57). The [original MIT license and copyright notice](LICENSES/Pawn-MIT.txt) apply to that material.

The [pinned model checkpoint and configuration](https://huggingface.co/d3xvn/pawn/tree/9ea0dd5fe91b95b2cb8b1cb8b7960c6a2f23a616) also originate with Deven Joshi and carry the same MIT notice. This repository provides tools to obtain the original files and project out the unused value head. The policy tensors are retained as trained.

HistoryPawn adds position history to the move selector, a NumPy inference path, checkpoint packing tools and a benchmark runner. The released opening fixture comes from the [CC0 Stockfish opening book](https://github.com/official-stockfish/books/tree/37751b08db745aa02babfa74056dd1168b9da803). Python and JavaScript dependencies are installed separately. The independent replayer uses [chess.js](https://github.com/jhlywa/chess.js/tree/v1.4.0) under BSD-2-Clause.
