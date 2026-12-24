# scrabble_ocr

On-device board reading for the ScrabbleML mobile app: port of the CNN path
of `src/scrabble/ocr.py`, as the web app drives it (`/api/warp` then
`/api/extract` with `engine=cnn`).

```
photo (RGB) + 4 corners of the 15x15 grid
  -> [optional] reduce to max_side          cv2.resize INTER_AREA
  -> order corners, warp, stretch to square  getPerspectiveTransform, warpPerspective, resize INTER_AREA
  -> 225 cells, 18 % inner margin            _slice_board_grid
  -> gray, CLAHE(2, 8x8), Gaussian 3x3, x2   _prep_cell_image (cubic)
  -> 32x32, (x/255 - 0.5)/0.5                torchvision Resize on PIL (bilinear)
  -> cnn_ocr.onnx through ONNX Runtime       one batch of 225
```

No OpenCV: `src/cv.rs` and `src/pil.rs` re-implement the OpenCV 5.1 and
Pillow routines above bit for bit (same fixed point, same float rounding,
FMAs where OpenCV's AVX2 build uses them). Rust never contracts `a*b + c` on
its own, so the phone computes exactly the same pixels as x86.

## Parity with Python

`tools/make_reference.py` (OpenCV + Pillow + onnxruntime, no torch) writes
the fixtures, and `cargo test` checks:

| What | Result |
| --- | --- |
| 32x32 inputs of the 882 labelled crops (`webdata/cnn_images_flat`) | byte-identical |
| Predictions on those crops | identical (98.2 % accuracy vs labels, as Python) |
| `pictures/IMG_5002.jpeg`, 8 corner placements (hand-placed + jittered, shuffled order): warped board, 225 inputs each | byte-identical |
| Predictions on those 8 boards | identical |
| INTER_AREA photo reduction | byte-identical |

Two things are outside our control and are measured instead:

* **Intel IPP.** The x86 OpenCV wheels hand `warpPerspective` and the
  cubic `resize` to IPP, which differs from OpenCV's own code by one grey
  level on some pixels. The fixtures use `cv2.ipp.setUseIPP(False)` (the
  code OpenCV runs on ARM); with IPP on, the 8 boards give the same
  predictions anyway (`pred_ipp` in `boards_reference.json`).
* **JPEG decoding.** The `image` crate does not decode exactly like
  libjpeg-turbo (up to 3 levels apart). Decoding in Rust changes 3 of the
  1,800 board cells, all low-confidence ones. In the app, prefer the
  platform decoder (Android's is libjpeg-turbo) and
  `scrabble_ocr_read_pixels`.

## Resolution

The web app warps the full-resolution photo, and so does the phone by
default (`max_side` stays available if memory or time on the A40 calls for
it). With the first model, reducing the test photo to 1500 px cost
accuracy (`BEDLIN`, `UAN`, `VQ` instead of `BERLIN`, `HAN`, `VA`); the
model retrained with the iPhone photos reads both correctly. On a desktop
x86 core, warp + 225 cells + CNN take about 140 ms for a 1134x2016 photo.

## Model

`cnn_ocr.onnx` is exported from `models/cnn_checkpoint/cnn_ocr.pt`
(`python -m scrabble.export_onnx`). It is trained on the 882 labelled crops
of `webdata/cnn_images_flat` plus the cells of the photos in `pictures/`
(`pictures/labels.json`, cut by `python -m scrabble.photo_dataset --jitter 6`):
six iPhone photos, one Galaxy A40 photo from the app's debug mode and seven
A40 photos of a game taken from the players' seats. `--jitter` adds crops
moved by up to 15 % of a square, because tiles do not lie in the middle of
their squares. Training adds phone-camera damage to the cells
(`--aug-degrade 0.5 --seed 7`: blur, loss of detail, low contrast, noise,
moire), 40 epochs.

Measured on the seven A40 photos of that game (1,575 squares, photos reduced
to 2016 px as in the app, true grid corners), errors left after the dictionary:

| | Errors |
| --- | --- |
| Before | 172 |
| Cells cut in the plane of the tiles' faces, same model | 10 |
| Same, model retrained without these seven photos | 4 |
| Same, model in the repository (trained with them, so not a fair test) | 2 |

The tile height was checked on the same photos.

What the damage brought to an earlier model:

Measured with `--aug-degrade 0.7`: trained
without the A40 photo and tested on it,
the network reads 218 of its 225 squares right instead of 201 (tiles: 96
of 102 instead of 78), and the whole chain (colour occupancy, dictionary)
leaves 3 errors instead of 24. Earlier, trained without one of the two
iPhone games and tested on it, the second model read 93 % of the tiles
right (the first one: 72 %).

## Using it

```bash
# ONNX Runtime is loaded at run time (ort "load-dynamic"):
export ORT_DYLIB_PATH=$(python -c "import onnxruntime,os;print(os.path.dirname(onnxruntime.__file__))")/capi/libonnxruntime.so.1.29.0
cargo test --release
cargo run --release --example read_board -- ../../../pictures/IMG_5002.jpeg \
    122.3,403.2,1103.4,404.5,1131.6,1403.1,79.3,1396.4
```

Without `ORT_DYLIB_PATH` the ONNX checks are skipped and only the pixel
parity is tested.

Rust API: `BoardOcr::new(model_bytes, ModelInfo::parse(json))`, then
`ocr.recognize(&photo, &corners, &OcrOptions::default())` gives a
`BoardReading` (label + probability per cell, `to_board_string()`).

C ABI for Flutter (`src/ffi.rs`, same conventions as `scrabble_core`):
`scrabble_ocr_new`, `scrabble_ocr_read_pixels` (RGB/RGBA buffer, e.g.
`Image.toByteData(format: rawRgba)`), `scrabble_ocr_read_encoded`
(JPEG/PNG bytes, EXIF orientation applied), `scrabble_ocr_free`,
`scrabble_ocr_string_free`. Results are JSON:
`{"ok":true,"micros":…,"rows":[15 strings],"probs":[225 numbers],…}`
(full layout in `src/ffi.rs`).

## Tiles stand above the board

The letters are printed on tiles about 5 mm thick. Seen from a player's seat,
they appear up to half a square away from their square on the far rows, and
cutting the squares on the board cuts the letters in two.
`pipeline::lift_corners` deduces the camera's position from the four corners
(focal length of a phone's main camera, photo not cropped) and moves the grid
up by `OcrOptions::tile_height` (0.25 square). 0 gives the web app's crops.

## From the network's guesses to the board

The network reads each square alone; two steps use what it cannot see.

* **Empty or occupied, from the colour** (`OcrOptions::colour_occupancy`,
  `pipeline::tile_fraction`): tiles are beige, the board's squares are
  coloured. On the first 7 photos of `pictures/` the share of light, grey pixels
  is 0.60 or more on every tile and 0.27 or less on every empty square, so
  above 0.45 the square holds a tile (the network picks the letter, "empty"
  left out) and below 0.33 it is empty. On the Galaxy A40 photo this alone
  fixes 12 of the 24 squares the network got wrong (tiles taken for empty
  squares).
* **Words from the dictionary** (`src/words.rs`, enabled by
  `BoardOcr::set_dictionary` / `scrabble_ocr_set_dictionary`): every run
  of 2+ tiles should be a word. Each square keeps its 5 best guesses; the
  correction picks, among them, the most likely board whose words are in
  the dictionary (a changed square costs the drop in log-probability, a
  word left invalid costs 7). Words still invalid are returned
  (`"doubtful"`) for the app to highlight. On the iPhone photos read with
  the first model, it removes a quarter of the errors (50 squares fixed,
  5 broken); on the A40 photo, 12 errors become 4.

`cargo run --release --example correct_board -- MODEL.onnx MODEL.json
DICT.dawg ../../../pictures` compares readings, corrected or not, to the
true boards of `pictures/labels.json`.

## Grid detection

`src/lattice.rs` finds the grid from its empty squares: small blue-green
parallelograms between the light lines, numbered step by step from one to its
neighbours with a homography, then the 15x15 window whose premium squares fall
on coloured squares. Slanted views, tiles, a hand, a rack or the box next to
the board do not disturb it. When it sees too few squares, `src/detect.rs`
falls back on the outline of the board, a comb of 16 lines and Hough lines
(see the module doc).

On the 14 photos of `pictures/labels.json` and `IMG_5002`: within 1 % of the
corners checked by eye. On the seven A40 photos taken from the players' seats,
the outline and lines alone found the grid once.

C ABI: `scrabble_ocr_detect_pixels` (RGB/RGBA photo) and
`scrabble_ocr_detect_yuv420` (camera preview frame, reduced to 640 px).
The latter takes the previous frame's corners, used only when too few empty
squares are seen: about 55 ms per frame on a desktop core. The board reading turns the grid upright by
itself (`"turns"` in the JSON).

## Rack

`src/rack.rs` finds the player's rack in a picture: light, nearly grey areas in
line, at six light levels. `BoardOcr::find_rack` cuts each row into 1 to 7 equal
tiles, lets the network tell which row and which cut read best, and settles
each letter by a vote between the light levels. A tile with nothing dark on it
is a blank. Tiles must stand out from what is behind them: on a white table the
rack is not found.

Tried on four Galaxy A40 photos of a rack (not in the repository, not used for
training) and 80 altered copies (darker, blurred, turned, slanted, smaller,
other table colours): all read right, except on a white table (4 more copies,
no rack found). They come from one game with one set of tiles. About 100 ms per
1440x1080 frame on a desktop.

C ABI: `scrabble_ocr_find_rack_yuv420` (camera preview frame).
`cargo run --release --example find_rack -- MODEL.onnx MODEL.json PHOTO...`
reads photos.

## Android

* `cargo ndk -t arm64-v8a build --release` builds `libscrabble_ocr.so`
  like `scrabble_core`. The crate also builds as a static library for
  `aarch64-linux-android` (checked here without the NDK); the final link
  needs the NDK.
* ONNX Runtime is not linked in: add
  `implementation("com.microsoft.onnxruntime:onnxruntime-android:1.22.0")`
  (or newer, at least 1.17) to the app, then open `libonnxruntime.so`
  before creating the OCR (`DynamicLibrary.open("libonnxruntime.so")` in
  Dart), or pass its path to `scrabble_ocr_new`.
* ONNX Runtime allows one environment per process; the crate creates it
  once and shares it between `BoardOcr` instances.
