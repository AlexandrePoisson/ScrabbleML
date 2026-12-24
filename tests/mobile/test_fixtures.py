import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from scrabble.board import Board  # noqa: E402
from scrabble.scoring import compute_play_score  # noqa: E402

FIXTURES = os.path.join(ROOT, "mobile", "fixtures")
ASSETS = os.path.join(ROOT, "mobile", "app", "assets")


def test_scoring_fixtures_match_python_scorer():
    with open(os.path.join(FIXTURES, "scoring.json"), encoding="utf-8") as f:
        cases = json.load(f)["cases"]
    assert len(cases) > 500
    boards = {}
    for c in cases:
        board = boards.setdefault(c["board"], Board.from_string(c["board"]))
        assert compute_play_score(board, c["word"], c["row"], c["col"], c["dir"], lang=c["lang"]) == c["score"]


def test_best_move_fixtures_are_well_formed():
    with open(os.path.join(ASSETS, "best_moves.json"), encoding="utf-8") as f:
        cases = json.load(f)["cases"]
    names = [c["name"] for c in cases]
    assert len(names) == len(set(names))
    for c in cases:
        Board.from_string(c["board"])
        assert os.path.exists(os.path.join(ASSETS, c["dict"] + ".dawg"))
        best = c["python_best"]
        if best is not None:
            board = Board.from_string(c["board"])
            assert compute_play_score(board, best["word"], best["row"], best["col"], best["dir"], lang=c["lang"]) == best["score"]
