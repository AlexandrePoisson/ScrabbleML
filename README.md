# Scrabble ML

An offline mobile app that reads a Scrabble board from a photo and finds the best move,
built with Flutter and Rust. The Python code that trains the tile-recognition network
and exports the app's assets lives in this repository too.

The original desktop web app and CLI are still here, but they are no longer the main way
to use the project. See [Desktop web app and CLI (legacy)](#desktop-web-app-and-cli-legacy)
and the `V01-Desktop` tag.

## Mobile app

The app runs fully offline: the dictionary, the tile model and both Rust libraries ship in
the APK. It has been tested on a Samsung Galaxy A40 (Android 11, arm64).

- **Board from a photo.** Use the live camera or a picked photo. The grid is found
  automatically, and you can drag the corners to adjust it. All 225 squares are read by
  a small CNN through ONNX Runtime, then cleaned up in two steps: tile colour decides
  whether a square is empty or occupied, and the dictionary corrects letters so that the
  words on the board are valid. Touch any square to fix it.
- **Best move.** Type the rack (`?` = blank), or read it with the camera button next to the
  field, to get the best moves with their scores
  and positions, preview a move on the board, and play it. The engine finds parallel plays
  and hooks, and adds the 50-point bonus for playing all 7 tiles. Dictionaries: French
  ODS8 (402,325 words) and a small English test list.
- **Dictionary mode.** Check whether a word is valid, search a pattern (`?` = one letter,
  `*` = any letters, e.g. `Z?UK`, `*ZOUKS`), list the anagrams of a rack using every
  letter, or list the shorter words it can make. Blanks are shown in red.
- **Speed test.** "Mesurer la vitesse", in the settings, runs 34 reference positions. On the Galaxy A40 the
  engine takes 1.9 ms per move on average and 8.7 ms at worst with ODS8, and its move is
  never worse than the Python engine's.
- **Settings.** Dictionary, 50-point bonus, number of moves listed, automatic photo, light or
  dark theme.
- **Keep the photos read** (in the settings). The app keeps board photos with their
  corrected reading and exports them as a zip, so the CNN can be retrained on real phone
  photos (see [Retrain the tile CNN](#retrain-the-tile-cnn)).

The UI is in French.

### Repository layout

| Path | What |
| --- | --- |
| `mobile/app/` | Flutter app (Android; the iOS project exists but is not wired to the Rust libraries yet) |
| `mobile/rust/scrabble_core/` | Move engine: DAWG dictionary, scoring, Appel-Jacobson move generation, dictionary search, C ABI |
| `mobile/rust/scrabble_ocr/` | Board reading: grid detection, perspective warp, cell preparation (bit-identical to the Python/OpenCV path), CNN via ONNX Runtime, dictionary correction |
| `mobile/app/assets/` | Generated assets, shipped in the APK and used by the Rust and Python tests: `*.dawg`, `cnn_ocr.onnx` + `.json`, `best_moves.json` |
| `mobile/fixtures/` | `scoring.json`, reference scores exported from the Python engine for the Rust tests |
| `src/scrabble/` | Python package: reference engine, OCR, CNN training, asset exports, legacy web app |
| `dictionaries/` | Word lists (`fr_ods8.txt`, small FR/EN test lists) |
| `models/cnn_checkpoint/` | Trained tile CNN (PyTorch) |
| `pictures/` | Board photos with their true boards (`labels.json`), used for training and tests |
| `webdata/` | Labelled cell crops (`cnn_images_flat`) and web app sessions |

More detail is in [`mobile/README.md`](mobile/README.md),
[`mobile/app/README.md`](mobile/app/README.md) (in French) and
[`mobile/rust/scrabble_ocr/README.md`](mobile/rust/scrabble_ocr/README.md).

### Build and install on Android (from Ubuntu)

Prerequisites, once:

1. **Flutter 3.50 or newer** (the snap works). `flutter doctor` must show the Android toolchain as OK.
2. **Android Studio** with the Android SDK, plus **NDK 28.2.13676358**: open *Settings >
   Languages & Frameworks > Android SDK > SDK Tools*, tick *Show Package Details*, and pick
   that version under *NDK (Side by side)*.
3. **Rust** from https://rustup.rs, then:
   ```bash
   rustup target add aarch64-linux-android armv7-linux-androideabi
   cargo install cargo-ndk
   ```

ONNX Runtime does not need a separate install: Gradle pulls it in as
`com.microsoft.onnxruntime:onnxruntime-android`.

Run on a phone with USB debugging enabled:

```bash
git clone https://github.com/AlexandrePoisson/ScrabbleML.git
cd ScrabbleML/mobile/app
flutter devices            # the phone must be listed
flutter run                # debug: logs, hot reload (r / R), q to quit
flutter run --release      # smooth UI, no hot reload
```

Before every Android build, Gradle runs `cargo ndk` to build `libscrabble_core.so` and
`libscrabble_ocr.so` for arm64-v8a and armeabi-v7a into
`android/app/src/main/jniLibs/`. The first build takes a few minutes. The Rust code is
always built in release mode, so timings are meaningful even with `flutter run`.

To build an APK and install it:

```bash
flutter build apk --release
adb install -r build/app/outputs/flutter-apk/app-release.apk
```

Common errors (NDK not found, `cargo` not found, `libscrabble_core.so` missing) are covered
in [`mobile/app/README.md`](mobile/app/README.md#problèmes-fréquents).

## Tests

GitHub Actions (`.github/workflows/ci.yml`) runs everything below on every push to `main`
and every pull request: the Python tests, the Rust engine and board-OCR tests (with ONNX
Runtime), `flutter analyze` + `flutter test`, and a release APK build. The APK (arm64 + armv7) is
kept as a build artifact for 14 days, so it can be installed with `adb install -r`.

Python (Python 3.10+):

```bash
uv venv
uv pip install -e ".[mobile]"       # torch, onnx and onnxruntime for the export tests
uv run pytest -q tests/move tests/mobile
uv run pytest -q tests/ocr          # legacy OCR tests (Tesseract or CNN)
```

Rust:

```bash
cd mobile/rust/scrabble_core
cargo test --release                    # parity with mobile/fixtures, dictionary search, C ABI
cargo run --release --example bench     # timings on the 34 reference positions

cd ../scrabble_ocr
# ONNX Runtime is loaded at run time; without this variable the ONNX checks are skipped
export ORT_DYLIB_PATH=$(python -c "import onnxruntime,os;print(os.path.dirname(onnxruntime.__file__))")/capi/libonnxruntime.so.<version>
cargo test --release
```

Flutter, using the real Rust engine on the desktop:

```bash
(cd mobile/rust/scrabble_core && cargo build --release)
cd mobile/app
flutter analyze
SCRABBLE_CORE_LIB=$PWD/../rust/scrabble_core/target/release/libscrabble_core.so flutter test
```

## Python tooling

### Retrain the tile CNN

The network (`SmallCNN` in `src/scrabble/cnn_ocr.py`, 32×32 grayscale input) classifies
each square as empty (`.`), a letter (`A`-`Z`) or a blank (`?`). It is trained on the
labelled crops in `webdata/cnn_images_flat` plus the cells cut from the photos in
`pictures/`.

1. **Collect phone photos (optional).** In the app, open "Prise de vue pour
   l'entraînement" and take several views of the board during a game, from different
   angles. Tap "Des lettres ont été posées" when tiles have been added. After the game,
   tap one view of each board and fix its misread squares: the other views of that board
   are labelled by the app when their reading agrees. Then share the zip with the export
   button and unzip it on the PC. Views left unchecked are exported too, without a label;
   the next step skips them.
2. **Cut the photo cells.** This warps each photo, turns it upright and writes 225 cells
   per photo with a manifest:
   ```bash
   python -m scrabble.photo_dataset --jitter 6              # photos listed in pictures/labels.json
   python -m scrabble.photo_dataset --jitter 6 --samples path/to/scrabble_training # plus the app's photos
   ```
3. **Train** on both sets in a single manifest:
   ```bash
   python - <<'EOF'
   import json
   from pathlib import Path
   with open("webdata/train_manifest.jsonl", "w") as f:
       for line in open("webdata/cnn_manifest_flat.jsonl"):
           r = json.loads(line); r["path"] = "cnn_images_flat/" + Path(r["path"]).name; f.write(json.dumps(r) + "\n")
       for line in open("webdata/cnn_images_photos/manifest.jsonl"):
           r = json.loads(line); r["path"] = "cnn_images_photos/" + r["path"]; f.write(json.dumps(r) + "\n")
   EOF
   python -m scrabble.cnn_ocr train --manifest webdata/train_manifest.jsonl \
       --out models/cnn_checkpoint --epochs 40 --aug-degrade 0.5 --seed 7
   ```
   `--aug-degrade` adds phone-camera damage (blur, noise, low contrast, moiré) to the
   training cells, which helps a lot on real phone photos.
4. **Export to ONNX and update the app:**
   ```bash
   python -m scrabble.export_onnx --verify-manifest webdata/cnn_manifest_flat.jsonl
   ```
   This writes `cnn_ocr.onnx` and `cnn_ocr.json` straight into `mobile/app/assets/`.
   `--verify-manifest` checks that ONNX Runtime and PyTorch give the same predictions.

The labelling and training UI of the web app (`/label`) still works for crops that come
from web app sessions.

### Regenerate the other mobile assets

```bash
python -m scrabble.dawg build dictionaries/fr_ods8.txt mobile/app/assets/fr_ods8.dawg
python -m scrabble.dawg check mobile/app/assets/fr_ods8.dawg dictionaries/fr_ods8.txt
python -m scrabble.export_fixtures      # mobile/fixtures/scoring.json + mobile/app/assets/best_moves.json
```

Every asset has a single copy, in `mobile/app/assets/`: the app, the Rust tests and the
Python tests all read it there, so there is nothing to copy after regenerating.

The DAWG is a minimal word automaton stored as a flat array of little-endian `u32`. The
format is documented in `src/scrabble/dawg.py`.

## Board format

Boards everywhere (CLI, fixtures, the app's text input) use 15 lines of 15 characters:
`.` for an empty square, `A`-`Z` for a tile, `a`-`z` for a blank tile. Racks use `?` for a
blank. Scoring supports French (`FR`) and English (`EN`) letter values.

## Desktop web app and CLI (legacy)

These are the first version of the project: a Flask web app and a CLI built on the
Python engine (`src/scrabble/move_generator.py`) and the OpenCV/Tesseract/CNN OCR
(`src/scrabble/ocr.py`). The `V01-Desktop` tag marks the repository as it was before the
mobile port. The Python engine is still the reference for the Rust tests. It is much
slower (about 3.5 s per move with ODS8), and it misses parallel plays, hooks and the
7-tile bonus.

Demo of the original OCR and best move:

[![Demo of OCR and Best Move](https://img.youtube.com/vi/uEeuumiCYeQ/hqdefault.jpg)](https://youtu.be/uEeuumiCYeQ)

Install and run the web app:

```bash
uv venv
uv pip install -e .                 # add ".[cnn]" for the CNN OCR, ".[easyocr]" for EasyOCR
uv run python -m scrabble.webapp    # http://127.0.0.1:8765
```

Routes: `/play` (best move, load a board from a picture), `/build` (corner, warp and debug
tool) and `/label` (labelling and CNN training). Sessions and files are stored under
`webdata/`. Tesseract OCR needs the system package (`sudo apt-get install tesseract-ocr`).

CLI examples:

```bash
uv run scrabble --rack READING --dict dictionaries/en_small.txt
uv run scrabble --rack TAQUIN --dict dictionaries/fr_small.txt --lang FR
uv run scrabble --rack TEAR --dict dictionaries/en_small.txt --board-string "$(cat board.txt)"
uv run scrabble --image path/to/board.jpg --rack READING --dict dictionaries/en_small.txt \
  --ocr-engine cnn --ocr-cnn-checkpoint models/cnn_checkpoint/cnn_ocr.pt --ocr-cnn-min-conf 0.5
```

`python -m scrabble.cnn_ocr` also provides `validate`, `infer` and `build-manifest`
subcommands (see `--help`).

## Roadmap

- Wire the Rust libraries into the iOS project.
- Read the rack from a photo in the app (the Rust OCR and its Dart binding exist, there is no screen yet).
- Strategy beyond the highest score (rack leave, endgame).
