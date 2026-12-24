# ScrabbleML mobile (Flutter + Rust), work in progress

Goal: run ScrabbleML fully offline on iOS and Android, with a Samsung
Galaxy A40 (Exynos 7904, 4 GB RAM, Android 11) as the minimum target.

## Architecture

| Layer | Technology | Source of truth |
| --- | --- | --- |
| UI (camera, corner adjustment, board, rack) | Flutter (`app/`) | test app: board, rack, best moves, timings |
| Bridge | `dart:ffi` over a small C ABI (`scrabble_core/src/ffi.rs`, JSON results) | done (test app) |
| Move engine | Rust crate, Appel-Jacobson on a DAWG | port of `src/scrabble/{board,scoring,move_generator}.py` |
| Board image processing (warp, 15×15 crops) | Rust (`image` / `imageproc`) | port of `src/scrabble/ocr.py` |
| Tile classifier | ONNX Runtime (`ort` crate) | `models/cnn_checkpoint/cnn_ocr.pt` exported to ONNX |

Labelling and training stay on the desktop (`/label`, `python -m scrabble.cnn_ocr train`).

## Plan

1. **Python exports** (this folder): dictionary DAWG, ONNX model, reference fixtures.
2. **Rust engine**: scoring + move generation, `cargo test` against `fixtures/`, benchmark.
3. **On-device OCR**: perspective warp + crops in Rust, CNN through ONNX Runtime.
4. **Flutter app**: a test app comes first (`app/`, see its README to run it on the phone), then camera + OCR.

## Rust engine (`rust/scrabble_core`)

Appel-Jacobson move generation on the DAWG, with cross-check masks per cell.
Compared with the Python engine it also finds parallel plays and hooks, and
adds the 50-point bonus for playing 7 tiles (`Rules::bingo_bonus`).

```bash
cd mobile/rust/scrabble_core
cargo test --release                      # parity with fixtures/
cargo run --release --example bench       # timings on the 34 reference positions
```

* Scores match the Python scorer on all 1,160 placements of `scoring.json`.
* Every placement Python considers legal is generated, with the same score.
* On the 34 reference positions the best move is never worse than Python's,
  and is better on 10 of them (hooks and parallel plays). Each Rust best move
  was re-checked with the Python scorer and dictionary.
* Speed on the ODS8 positions (x86 desktop core): 0.6 ms on average, 3.2 ms at
  worst (two blanks), against about 3.5 s for the Python engine.
* Measured on the Galaxy A40 (test app, "Mesurer la vitesse", 2026-11-29):
  34/34 positions at least as good as Python; ODS8 mean 1.88 ms, median
  1.6 ms, max 8.68 ms per move (including the FFI call).

## Assets

All generated assets live once, in `app/assets/`, where the app, the Rust
tests and the Python tests read them. Regenerate everything from the repository root (needs `uv pip install -e ".[mobile]"`):

```bash
python -m scrabble.dawg build dictionaries/fr_ods8.txt mobile/app/assets/fr_ods8.dawg
python -m scrabble.dawg build dictionaries/fr_small.txt mobile/app/assets/fr_small.dawg
python -m scrabble.dawg build dictionaries/en_small.txt mobile/app/assets/en_small.dawg
python -m scrabble.export_onnx --verify-manifest webdata/cnn_manifest_flat.jsonl
python -m scrabble.export_fixtures
```

### `app/assets/*.dawg`

Minimal DAWG as a flat array of little-endian `u32` (ODS8: 402,325 words in
449 KB). Readable in Rust with no parsing beyond `u32::from_le_bytes`, e.g.
from `include_bytes!`. The exact layout is documented in
`src/scrabble/dawg.py`, which also contains the reference reader:

* 8-word header: magic `DAWG`, version 1, edge count, root index, word count,
  max and min word length, reserved.
* Each edge: bits 0-4 letter (`A` = 0), bit 5 end of word, bit 6 last edge of
  its node, bits 7-31 index of the child's first edge (0 = leaf). Edge 0 is a
  dummy so that 0 can mean "no child".

Same word filter as the Python engine: `A-Z` only, 2 to 15 letters.

### `app/assets/cnn_ocr.onnx` + `cnn_ocr.json`

Input `input` `[batch, 1, 32, 32]` float32, output `logits` `[batch, 28]`.
`cnn_ocr.json` gives the alphabet (`.` empty, `A`-`Z`, `?` blank) and the
preprocessing to reproduce: grayscale, bilinear resize to 32×32, `x/255`,
then `(x - 0.5) / 0.5`. ONNX Runtime matches PyTorch on all 882 labelled
crops (max logit difference 6e-5).

### `fixtures/scoring.json` and `app/assets/best_moves.json`

* `fixtures/scoring.json`: 1,160 placements with the exact Python score, the full main
  word formed and the validity of main and cross-words. The Rust scorer must
  match every score.
* `app/assets/best_moves.json` (shipped in the app for its speed test): 34 positions (README regression cases, unit-test cases,
  self-play mid-game boards on ODS8) with the Python engine's best move.

The Python engine is a **lower bound**, not an exact target, because it:

* only finds plays whose main word goes through a tile already on the board
  (parallel plays and hooks are missed: with `CAT` on the board and rack `SO`
  it plays `CATS` instead of `SO` + `CATS`);
* does not add the 50-point bonus for playing all 7 tiles;
* rebuilds the whole trie on every call (about 3.5 s per ODS8 move on a desktop).

The Rust engine must find a move scoring at least `python_best.score`
(without the bonus), and Python's move must be legal with the same score.
