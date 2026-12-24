"""Export reference cases from the Python engine as JSON for the Rust port.

The Python engine stays the reference implementation. This script records:

* ``scoring.json``: placements with their score from ``compute_play_score``,
  the full main word they form and whether their cross-words are valid. The
  Rust scorer must reproduce every score exactly.
* ``best_moves.json``: positions (README regression cases, unit-test cases
  and self-play mid-game boards) with the Python engine's best move.

Known limits of the Python engine, which the Rust engine is expected to fix,
so ``best_moves.json`` is a lower bound and not an exact target:

* it only generates plays whose main word runs through an existing tile, so
  parallel plays and hooks that touch the board only via cross-words are
  missed;
* it does not add the 50-point bonus for playing all 7 tiles.

So the Rust engine must find a move scoring at least ``python_best.score``
(without bonus), and Python's move must be legal and score the same under the
Rust scorer.

Usage::

    python -m scrabble.export_fixtures

``scoring.json`` goes to ``mobile/fixtures/`` (``--out``) and
``best_moves.json`` to ``mobile/app/assets/`` (``--assets``), because the app
ships it for its speed test. The Rust tests read both from there.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .board import BOARD_SIZE, Board
from .move_generator import (
    _cross_words_valid,
    _full_main_word_formed,
    best_move,
    load_dictionary,
)
from .scoring import compute_play_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Standard French tile distribution (102 tiles, '?' = blank).
FR_BAG = (
    "A" * 9 + "B" * 2 + "C" * 2 + "D" * 3 + "E" * 15 + "F" * 2 + "G" * 2 + "H" * 2
    + "I" * 8 + "J" + "K" + "L" * 5 + "M" * 3 + "N" * 6 + "O" * 6 + "P" * 2 + "Q"
    + "R" * 6 + "S" * 6 + "T" * 6 + "U" * 6 + "V" * 2 + "W" + "X" + "Y" + "Z" + "??"
)


def board_to_string(board: Board) -> str:
    return "\n".join("".join(ch if ch else "." for ch in row) for row in board.grid)


def apply_move(board: Board, word: str, row: int, col: int, dir_: str) -> Board:
    dr, dc = (0, 1) if dir_ == "H" else (1, 0)
    grid = [list(r) for r in board.grid]
    for i, ch in enumerate(word):
        r, c = row + i * dr, col + i * dc
        if grid[r][c] is None:
            grid[r][c] = ch
    return Board(grid)


def tiles_placed(board: Board, word: str, row: int, col: int, dir_: str) -> str:
    dr, dc = (0, 1) if dir_ == "H" else (1, 0)
    out = []
    for i, ch in enumerate(word):
        if board.grid[row + i * dr][col + i * dc] is None:
            out.append("?" if ch.islower() else ch)
    return "".join(out)


def _move_dict(move: Optional[Tuple[str, int, int, str, int]]) -> Optional[Dict[str, Any]]:
    if move is None:
        return None
    w, r, c, d, s = move
    return {"word": w, "row": r, "col": c, "dir": d, "score": s}


# --- fixed cases (README + unit tests) --------------------------------------

BOARD_CAT = """
...............
...............
...............
...............
...............
...............
.......CAT.....
.........H.....
.........E.....
...............
...............
...............
...............
...............
...............
"""

README_GRILL = """
...............
...............
...............
...............
...............
...D...........
...A...........
...GRILL.......
...U...........
...o...........
...N...........
...S...........
...............
...............
...............
"""

README_CROSS = """
.......MODELENT
.......A.....O.
.......L.....D.
..TAVELLE....A.
....I..E.....L.
....N........E.
....M..........
.AUREOLA.......
....S..........
...............
...............
...............
...............
...............
...............
"""

README_FANEZ = """
...............
...............
...............
...............
...............
...............
...............
.......FANEZ...
...............
...............
...............
...............
...............
...............
...............
"""

EMPTY = "\n".join(["." * BOARD_SIZE] * BOARD_SIZE)

FIXED_CASES = [
    # name, board, rack, dict, lang
    ("empty_reading_en", EMPTY, "READING", "en_small", "EN"),
    ("cat_s_en", BOARD_CAT, "S", "en_small", "EN"),
    ("cat_blank_en", BOARD_CAT, "?", "en_small", "EN"),
    ("cat_tear_en", BOARD_CAT, "TEAR", "en_small", "EN"),
    ("empty_qi_en", EMPTY, "QI", "fr_small", "EN"),
    ("empty_qi_fr", EMPTY, "QI", "fr_small", "FR"),
    ("readme_grill_ods8", README_GRILL, "DIR?AKN", "fr_ods8", "FR"),
    ("readme_cross_ods8", README_CROSS, "EIRRLSB", "fr_ods8", "FR"),
    ("readme_fanez_ods8", README_FANEZ, "A?MELNR", "fr_ods8", "FR"),
    ("empty_taquin_fr", EMPTY, "TAQUIN", "fr_small", "FR"),
]


class _Dicts:
    def __init__(self) -> None:
        self._cache: Dict[str, Set[str]] = {}

    def get(self, key: str) -> Set[str]:
        if key not in self._cache:
            self._cache[key] = load_dictionary(os.path.join(ROOT, "dictionaries", f"{key}.txt"))
        return self._cache[key]


def _best(board: Board, rack: str, words: Set[str], lang: str) -> Tuple[Optional[tuple], float]:
    t0 = time.perf_counter()
    move = best_move(board, rack, words, lang=lang)
    return move, time.perf_counter() - t0


def self_play_cases(dicts: _Dicts, games: int, turns: int, seed: int) -> List[Dict[str, Any]]:
    """Mid-game positions produced by the Python engine playing against itself."""
    rng = random.Random(seed)
    words = dicts.get("fr_ods8")
    cases = []
    for g in range(games):
        bag = list(FR_BAG)
        rng.shuffle(bag)
        board = Board.empty()
        rack = ""
        for t in range(turns):
            while len(rack) < 7 and bag:
                rack += bag.pop()
            move, dt = _best(board, rack, words, "FR")
            cases.append({
                "name": f"selfplay_g{g}_t{t}",
                "board": board_to_string(board),
                "rack": rack,
                "dict": "fr_ods8",
                "lang": "FR",
                "python_best": _move_dict(move),
                "python_seconds": round(dt, 3),
            })
            if move is None:
                break
            w, r, c, d, _ = move
            used = tiles_placed(board, w, r, c, d)
            for ch in used:
                rack = rack.replace(ch, "", 1)
            board = apply_move(board, w, r, c, d)
    return cases


def scoring_cases(
    boards: Sequence[Tuple[str, str, str]], dicts: _Dicts, per_board: int, seed: int
) -> List[Dict[str, Any]]:
    """Random placements of dictionary words, scored by the Python scorer."""
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    for board_str, dict_key, lang in boards:
        board = Board.from_string(board_str)
        words = dicts.get(dict_key)
        pool = sorted(w for w in words if 2 <= len(w) <= 8)
        found = 0
        attempts = 0
        while found < per_board and attempts < per_board * 400:
            attempts += 1
            word = rng.choice(pool)
            d = rng.choice("HV")
            dr, dc = (0, 1) if d == "H" else (1, 0)
            row = rng.randrange(BOARD_SIZE - (len(word) - 1) * dr)
            col = rng.randrange(BOARD_SIZE - (len(word) - 1) * dc)
            # Use a blank for a random newly placed letter one time in four.
            letters = list(word)
            free = [i for i in range(len(word)) if board.grid[row + i * dr][col + i * dc] is None]
            if not free:
                continue
            if rng.random() < 0.25:
                i = rng.choice(free)
                letters[i] = letters[i].lower()
            w = "".join(letters)
            score = compute_play_score(board, w, row, col, d, lang=lang)
            if score is None:
                continue
            touches = any(
                board.grid[r][c] is not None
                for i in range(len(w))
                for r, c in [(row + i * dr + a, col + i * dc + b) for a, b in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]
                if 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE
            )
            if not board.is_empty() and not touches:
                continue  # keep the fixtures on connected plays
            full, fr, fc = _full_main_word_formed(board, w, row, col, d)
            out.append({
                "board": board_str,
                "lang": lang,
                "dict": dict_key,
                "word": w,
                "row": row,
                "col": col,
                "dir": d,
                "score": score,
                "full_word": full,
                "full_row": fr,
                "full_col": fc,
                "full_word_score": compute_play_score(board, full, fr, fc, d, lang=lang),
                "main_word_valid": full.upper() in words,
                "cross_words_valid": _cross_words_valid(board, w, row, col, d, words),
            })
            found += 1
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Export Python-engine reference cases as JSON")
    p.add_argument("--out", default=os.path.join(ROOT, "mobile", "fixtures"),
                   help="directory for scoring.json")
    p.add_argument("--assets", default=os.path.join(ROOT, "mobile", "app", "assets"),
                   help="directory for best_moves.json (shipped in the app)")
    p.add_argument("--games", type=int, default=3)
    p.add_argument("--turns", type=int, default=8)
    p.add_argument("--scoring-per-board", type=int, default=40)
    p.add_argument("--seed", type=int, default=20261129)
    args = p.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.assets, exist_ok=True)
    dicts = _Dicts()

    best_cases: List[Dict[str, Any]] = []
    for name, board_str, rack, dict_key, lang in FIXED_CASES:
        board = Board.from_string(board_str)
        move, dt = _best(board, rack, dicts.get(dict_key), lang)
        best_cases.append({
            "name": name,
            "board": board_to_string(board),
            "rack": rack,
            "dict": dict_key,
            "lang": lang,
            "python_best": _move_dict(move),
            "python_seconds": round(dt, 3),
        })
    best_cases += self_play_cases(dicts, args.games, args.turns, args.seed)

    boards = [(c["board"], c["dict"], c["lang"]) for c in best_cases]
    unique_boards = list(dict.fromkeys(boards))
    scoring = scoring_cases(unique_boards, dicts, args.scoring_per_board, args.seed)

    meta = {
        "generator": "python -m scrabble.export_fixtures",
        "seed": args.seed,
        "board_format": "15 lines of 15 chars joined by \\n: '.' empty, 'A'-'Z' tile, 'a'-'z' blank tile",
        "word_format": "uppercase = tile from rack or board, lowercase = blank tile",
        "dir": "H = left to right along a row, V = top to bottom along a column",
        "coords": "row and col are 0-based; (7, 7) is the centre star",
        "dict": "dictionaries/<dict>.txt, compiled to mobile/app/assets/<dict>.dawg",
        "notes": [
            "python_best is a lower bound: the Python engine misses parallel/hook plays",
            "scores exclude the 50-point bonus for using all 7 tiles",
        ],
    }
    with open(os.path.join(args.assets, "best_moves.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "cases": best_cases}, f, indent=1, ensure_ascii=False)
        f.write("\n")
    with open(os.path.join(args.out, "scoring.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "cases": scoring}, f, indent=1, ensure_ascii=False)
        f.write("\n")

    total = sum(c["python_seconds"] for c in best_cases)
    print(f"best_moves.json: {len(best_cases)} cases (python total {total:.1f}s)")
    print(f"scoring.json: {len(scoring)} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
