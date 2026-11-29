"""Compact DAWG (minimal acyclic word automaton) export for the mobile engine.

The mobile app (Flutter + Rust) cannot afford a pointer-based trie for the
~400k words of ODS8, so the dictionary is compiled ahead of time into a
minimal DAWG and shipped as a flat little-endian ``u32`` array that Rust can
read without any parsing step.

Binary format (version 1), all values little-endian ``u32``::

    header[0] = MAGIC (0x47574144, the bytes b"DAWG")
    header[1] = VERSION (1)
    header[2] = edge_count  (number of u32 edge words that follow the header)
    header[3] = root        (index of the root node's first edge, 0 = empty dict)
    header[4] = word_count
    header[5] = max_word_len
    header[6] = min_word_len
    header[7] = reserved (0)
    edges[edge_count]

A node is stored as a contiguous run of edges sorted by letter; the node is
identified by the index of its first edge. Edge index 0 is a reserved dummy,
so a child index of 0 means "no outgoing edges". Each edge word packs::

    bits 0..4   letter (0 = 'A' .. 25 = 'Z')
    bit  5      END_OF_WORD: the path up to and including this edge is a word
    bit  6      LAST: last edge of its node
    bits 7..31  child node index (first edge of the child), 0 if leaf

Usage::

    python -m scrabble.dawg build dictionaries/fr_ods8.txt mobile/assets/dict/fr_ods8.dawg
    python -m scrabble.dawg check mobile/assets/dict/fr_ods8.dawg dictionaries/fr_ods8.txt
"""

from __future__ import annotations

import argparse
import struct
import sys
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

MAGIC = 0x47574144  # b"DAWG" read as little-endian u32
VERSION = 1
HEADER_WORDS = 8

LETTER_MASK = 0x1F
END_OF_WORD = 1 << 5
LAST_EDGE = 1 << 6
CHILD_SHIFT = 7
MAX_CHILD_INDEX = (1 << (32 - CHILD_SHIFT)) - 1

BOARD_SIZE = 15


def normalize_words(
    words: Iterable[str], min_len: int = 2, max_len: int = BOARD_SIZE
) -> List[str]:
    """Same filtering as the Python engine's trie: A-Z only, 2..15 letters."""
    out = set()
    for w in words:
        word = w.strip().upper()
        if not (min_len <= len(word) <= max_len):
            continue
        if all("A" <= ch <= "Z" for ch in word):
            out.add(word)
    return sorted(out)


def load_word_file(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return normalize_words(f)


class _Node:
    __slots__ = ("edges", "final", "id")

    def __init__(self, nid: int) -> None:
        self.edges: Dict[str, "_Node"] = {}
        self.final = False
        self.id = nid

    def key(self) -> Tuple:
        return (self.final, tuple((ch, child.id) for ch, child in self.edges.items()))


class _Builder:
    """Daciuk et al. incremental construction from sorted input."""

    def __init__(self) -> None:
        self._next_id = 0
        self.root = self._new()
        self._register: Dict[Tuple, _Node] = {}
        self._unchecked: List[Tuple[_Node, str, _Node]] = []
        self._prev = ""

    def _new(self) -> _Node:
        n = _Node(self._next_id)
        self._next_id += 1
        return n

    def _minimize(self, down_to: int) -> None:
        while len(self._unchecked) > down_to:
            parent, ch, child = self._unchecked.pop()
            key = child.key()
            existing = self._register.get(key)
            if existing is not None:
                parent.edges[ch] = existing
            else:
                self._register[key] = child

    def insert(self, word: str) -> None:
        if word <= self._prev:
            raise ValueError("words must be inserted in strictly increasing order")
        common = 0
        for a, b in zip(word, self._prev):
            if a != b:
                break
            common += 1
        self._minimize(common)
        node = self.root if not self._unchecked else self._unchecked[-1][2]
        for ch in word[common:]:
            child = self._new()
            node.edges[ch] = child
            self._unchecked.append((node, ch, child))
            node = child
        node.final = True
        self._prev = word

    def finish(self) -> _Node:
        self._minimize(0)
        return self.root


def build_edges(words: Sequence[str]) -> Tuple[List[int], int]:
    """Build the minimal DAWG and return (edges, root_index)."""
    b = _Builder()
    for w in words:
        b.insert(w)
    root = b.finish()
    if not root.edges:
        return [0], 0

    # Assign each distinct node with outgoing edges a contiguous slot (BFS order).
    position: Dict[int, int] = {}
    order: List[_Node] = []
    next_pos = 1  # edge 0 is the reserved dummy
    stack = [root]
    position[root.id] = next_pos
    next_pos += len(root.edges)
    while stack:
        node = stack.pop()
        order.append(node)
        for child in node.edges.values():
            if child.edges and child.id not in position:
                position[child.id] = next_pos
                next_pos += len(child.edges)
                stack.append(child)

    if next_pos - 1 > MAX_CHILD_INDEX:
        raise ValueError("dictionary too large for 25-bit child indices")

    edges = [0] * next_pos
    for node in order:
        base = position[node.id]
        items = sorted(node.edges.items())
        for i, (ch, child) in enumerate(items):
            val = ord(ch) - ord("A")
            if child.final:
                val |= END_OF_WORD
            if i == len(items) - 1:
                val |= LAST_EDGE
            if child.edges:
                val |= position[child.id] << CHILD_SHIFT
            edges[base + i] = val
    return edges, position[root.id]


def encode(words: Sequence[str]) -> bytes:
    words = normalize_words(words)
    edges, root = build_edges(words)
    max_len = max((len(w) for w in words), default=0)
    min_len = min((len(w) for w in words), default=0)
    header = [MAGIC, VERSION, len(edges), root, len(words), max_len, min_len, 0]
    return struct.pack(f"<{HEADER_WORDS + len(edges)}I", *header, *edges)


class Dawg:
    """Reader for the binary format (reference implementation for the Rust port)."""

    def __init__(self, data: bytes) -> None:
        if len(data) < HEADER_WORDS * 4 or len(data) % 4:
            raise ValueError("truncated DAWG file")
        header = struct.unpack_from(f"<{HEADER_WORDS}I", data, 0)
        if header[0] != MAGIC:
            raise ValueError("bad magic")
        if header[1] != VERSION:
            raise ValueError(f"unsupported DAWG version {header[1]}")
        edge_count = header[2]
        if len(data) != (HEADER_WORDS + edge_count) * 4:
            raise ValueError("edge count does not match file size")
        self.root = header[3]
        self.word_count = header[4]
        self.max_word_len = header[5]
        self.min_word_len = header[6]
        self.edges = struct.unpack_from(f"<{edge_count}I", data, HEADER_WORDS * 4)

    @classmethod
    def load(cls, path: str) -> "Dawg":
        with open(path, "rb") as f:
            return cls(f.read())

    def children(self, node: int) -> Iterator[Tuple[str, bool, int]]:
        """Yield (letter, end_of_word, child_node) for a node index."""
        if node == 0:
            return
        i = node
        while True:
            e = self.edges[i]
            yield chr(ord("A") + (e & LETTER_MASK)), bool(e & END_OF_WORD), e >> CHILD_SHIFT
            if e & LAST_EDGE:
                return
            i += 1

    def step(self, node: int, letter: str) -> Optional[Tuple[bool, int]]:
        for ch, eow, child in self.children(node):
            if ch == letter:
                return eow, child
            if ch > letter:
                return None
        return None

    def __contains__(self, word: str) -> bool:
        node, eow = self.root, False
        if not word:
            return False
        for ch in word.upper():
            res = self.step(node, ch)
            if res is None:
                return False
            eow, node = res
        return eow

    def words(self) -> Iterator[str]:
        """Enumerate all words in lexicographic order."""

        def walk(node: int, prefix: str) -> Iterator[str]:
            for ch, eow, child in self.children(node):
                if eow:
                    yield prefix + ch
                if child:
                    yield from walk(child, prefix + ch)

        return walk(self.root, "")

def _cmd_build(args: argparse.Namespace) -> int:
    import os

    words = load_word_file(args.input)
    data = encode(words)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as f:
        f.write(data)
    print(f"{args.output}: {len(words)} words, {len(data)} bytes")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    d = Dawg.load(args.dawg)
    expected = load_word_file(args.words)
    got = sorted(d.words())
    if got != expected:
        missing = set(expected) - set(got)
        extra = set(got) - set(expected)
        print(f"MISMATCH: {len(missing)} missing, {len(extra)} extra", file=sys.stderr)
        return 1
    if d.word_count != len(expected):
        print("MISMATCH: header word_count", file=sys.stderr)
        return 1
    print(f"OK: {len(got)} words")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="compile a word list into a binary DAWG")
    b.add_argument("input")
    b.add_argument("output")
    c = sub.add_parser("check", help="verify a DAWG holds exactly a word list")
    c.add_argument("dawg")
    c.add_argument("words")
    args = p.parse_args(argv)
    return {"build": _cmd_build, "check": _cmd_check}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
