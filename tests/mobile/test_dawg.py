import os
import struct
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from scrabble import dawg  # noqa: E402


def test_roundtrip_small_dictionaries():
    for name in ("en_small", "fr_small"):
        words = dawg.load_word_file(os.path.join(ROOT, "dictionaries", f"{name}.txt"))
        d = dawg.Dawg(dawg.encode(words))
        assert list(d.words()) == words
        assert d.word_count == len(words)


def test_contains_and_prefixes():
    d = dawg.Dawg(dawg.encode(["CAT", "CATS", "CAR", "SCAT", "AT"]))
    for w in ("CAT", "CATS", "CAR", "SCAT", "AT", "cat"):
        assert w in d
    for w in ("CA", "C", "", "CATSS", "DOG", "SCA"):
        assert w not in d


def test_filters_like_python_engine():
    d = dawg.Dawg(dawg.encode(["A", "OK", "ÉTÉ", "NO-GO", "X" * 16, "abc"]))
    assert sorted(d.words()) == ["ABC", "OK"]
    assert d.min_word_len == 2 and d.max_word_len == 3


def test_suffixes_are_shared():
    # Minimal automaton: the common suffix "ING" is stored once.
    words = sorted(["WALKING", "TALKING", "BALKING"])
    edges, _ = dawg.build_edges(words)
    # dummy + root(3) + A + L + K + I + N + G (shared after the first letter)
    assert len(edges) == 1 + 3 + 6


def test_header_layout():
    data = dawg.encode(["AB", "AC"])
    header = struct.unpack_from("<8I", data, 0)
    assert data[:4] == b"DAWG"
    assert header[1] == dawg.VERSION
    assert len(data) == (8 + header[2]) * 4
    assert header[4] == 2


def test_bad_files_rejected():
    with pytest.raises(ValueError):
        dawg.Dawg(b"XXXX" + b"\0" * 28)
    with pytest.raises(ValueError):
        dawg.Dawg(dawg.encode(["AB"])[:-4])


def test_committed_small_asset_is_up_to_date():
    path = os.path.join(ROOT, "mobile", "assets", "dict", "fr_small.dawg")
    words = dawg.load_word_file(os.path.join(ROOT, "dictionaries", "fr_small.txt"))
    with open(path, "rb") as f:
        assert f.read() == dawg.encode(words)
