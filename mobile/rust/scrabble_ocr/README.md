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
| Predictions on those crops | identical (99.2 % accuracy vs labels, as Python) |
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
of `webdata/cnn_images_flat` plus the 1,350 cells of the six iPhone photos
in `pictures/` (`pictures/labels.json`, cut by
`python -m scrabble.photo_dataset`). Trained without one of the two games
in those photos and tested on it, it reads 93 % of the tiles right (the
first model: 72 %).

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
`{"ok":true,"micros":…,"rows":[15 strings],"probs":[225 numbers]}`.

## Grid detection

`src/detect.rs` finds the grid without help: board outline from its
blue-green colour, a comb of 16 lines fitted inside it, refinement on the
line response, premium squares to settle one-cell shifts, Hough lines as a
fallback (see the module doc). On the 7 photos of `pictures/`: within 1 %
of the corners checked by eye, about 0.3 s per photo with the fine pass.

C ABI: `scrabble_ocr_detect_pixels` (RGB/RGBA photo) and
`scrabble_ocr_detect_yuv420` (camera preview frame, reduced to 640 px).
The latter takes the previous frame's corners to follow the grid instead
of searching it again: on simulated hand-held sequences, 45-70 ms per
frame instead of about 150 ms on a desktop core, within 6 % of the grid
(a full search: 2.5 %). The board reading turns the grid upright by
itself (`"turns"` in the JSON).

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
