//! Rack reading on a synthetic rack: the BERLIN tiles cut from the test
//! board photo, spaced irregularly on a dark strip, plus an empty slot.
#![cfg(feature = "onnx")]

use std::path::Path;

use scrabble_ocr::{pipeline, BoardOcr, Img};

fn synthetic_rack() -> (Img, usize) {
    let fix = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/IMG_5002_1500.png");
    let rgb = image::open(fix).unwrap().to_rgb8();
    let (w, h) = rgb.dimensions();
    let photo = Img::from_raw(w as usize, h as usize, 3, rgb.into_raw());
    let corners = [
        [91.0, 300.0],
        [821.0, 301.0],
        [842.0, 1044.0],
        [59.0, 1039.0],
    ];
    let board = pipeline::warp_board(&photo, &corners).unwrap();
    let e = pipeline::grid_edges(board.width);
    // Row 9 (index 8), columns 1-6: B E R L I N.
    let (y0, y1) = (e[8], e[9]);
    let tiles: Vec<Img> = (0..6)
        .map(|c| board.crop(e[c] + 1, y0 + 1, e[c + 1] - 1, y1 - 1))
        .collect();
    let th = y1 - y0 - 2;
    let gaps = [9, 3, 14, 5, 2, 11, 60, 8]; // irregular spacing, wide empty slot
    let width =
        tiles.iter().map(|t| t.width).sum::<usize>() + gaps.iter().take(7).sum::<usize>() + 8;
    let height = th + 16;
    let mut strip = Img::from_raw(width, height, 3, vec![35; width * height * 3]);
    let mut x = gaps[0];
    for (i, t) in tiles.iter().enumerate() {
        for yy in 0..t.height {
            let src = t.row(yy);
            let d = ((yy + 8) * width + x) * 3;
            strip.data[d..d + src.len()].copy_from_slice(src);
        }
        x += t.width + gaps[i + 1];
    }
    (strip, 6)
}

#[test]
fn reads_berlin_from_a_rack_strip() {
    let (strip, n) = synthetic_rack();
    let spans = pipeline::rack_tile_spans(&strip, 7);
    assert_eq!(spans.len(), n, "tiles found: {spans:?}");
    if std::env::var_os("ORT_DYLIB_PATH").is_none() {
        eprintln!("ORT_DYLIB_PATH not set: skipping the CNN part");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models");
    let mut ocr = BoardOcr::from_files(dir.join("cnn_ocr.onnx"), dir.join("cnn_ocr.json")).unwrap();
    let inputs = pipeline::rack_inputs(&strip, 7, 0.18, 32);
    let letters: String = ocr
        .classify(&inputs)
        .unwrap()
        .iter()
        .map(|c| c.label)
        .collect();
    assert_eq!(letters, "BERLIN");
}
