//! Finding a rack in a picture and reading it: a rack drawn on a dark table,
//! seen at an angle, with tiles cut from the test board photo. Needs
//! ORT_DYLIB_PATH, skipped otherwise.
#![cfg(feature = "onnx")]

use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};

use scrabble_ocr::{cv, ffi, pipeline, BoardOcr, Img, OcrOptions};

fn asset(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../app/assets")
        .join(name)
}

fn ocr() -> Option<BoardOcr> {
    if std::env::var_os("ORT_DYLIB_PATH").is_none() {
        eprintln!("ORT_DYLIB_PATH not set: skipping");
        return None;
    }
    Some(BoardOcr::from_files(asset("cnn_ocr.onnx"), asset("cnn_ocr.json")).unwrap())
}

const W: usize = 1080;
const H: usize = 1440;

fn fill(img: &mut Img, x0: usize, y0: usize, x1: usize, y1: usize, c: [u8; 3]) {
    for y in y0..y1 {
        for x in x0..x1 {
            let o = (y * img.width + x) * 3;
            img.data[o..o + 3].copy_from_slice(&c);
        }
    }
}

/// `letters` (among BERLIN, `?` a blank, a space an empty place) on a rack,
/// with a sheet of paper and a box on the table.
fn scene(letters: &str) -> Img {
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
    const T: usize = 96;
    let mut img = Img::from_raw(W, H, 3, [28, 24, 24].repeat(W * H));
    fill(&mut img, 0, 0, 500, 300, [235, 232, 225]); // paper, cut off
    fill(&mut img, 700, 150, 900, 420, [225, 222, 210]); // paper
    fill(&mut img, 120, 760, 960, 910, [20, 85, 95]); // rack
    let mut x = 170;
    for l in letters.chars() {
        if l != ' ' {
            fill(&mut img, x, 750, x + T, 750 + T, [212, 208, 196]);
            if let Some(c) = "BERLIN".find(l) {
                // Row 9 of the board: B E R L I N. The middle of the tile
                // only, its sides show the board.
                let m = 5;
                let cell = board.crop(e[c] + m, e[8] + m, e[c + 1] - m, e[9] - m);
                let t = cv::resize(&cell, T - 8, T - 8, cv::Inter::Linear);
                for yy in 0..t.height {
                    let o = ((754 + yy) * W + x + 4) * 3;
                    img.data[o..o + t.width * 3].copy_from_slice(t.row(yy));
                }
            }
        }
        x += T + 2;
    }
    img
}

/// The scene seen turned by `turn` degrees around its centre, the right side
/// further away.
fn seen(img: &Img, turn: f64) -> Img {
    let (s, c) = turn.to_radians().sin_cos();
    let (cx, cy) = (W as f64 / 2.0, H as f64 / 2.0);
    let (w, h) = (W as f64, H as f64);
    let at = |x: f64, y: f64| {
        let (x, y) = ((x - cx) * 0.85, (y - cy) * 0.85);
        [(cx + c * x - s * y) as f32, (cy + s * x + c * y) as f32]
    };
    let m = cv::get_perspective_transform(
        &[
            [0.0, 0.0],
            [w as f32, 0.0],
            [w as f32, h as f32],
            [0.0, h as f32],
        ],
        &[at(0.0, 0.0), at(w, 0.1 * h), at(w, 0.9 * h), at(0.0, h)],
    )
    .unwrap();
    cv::warp_perspective(img, &m, W, H).unwrap()
}

#[test]
fn finds_and_reads_the_rack() {
    let Some(mut ocr) = ocr() else { return };
    for (rack, want) in [
        ("BERLINE", "BERLINE"),
        ("LI BENR", "LIBENR"),
        ("RE?LIB", "RE?LIB"),
        ("NEB", "NEB"),
    ] {
        for turn in [0.0, -12.0, 25.0] {
            let img = seen(&scene(rack), turn);
            let r = ocr.find_rack(&img, [1.0, 0.0], &OcrOptions::default());
            let r = r.unwrap().expect("no rack found");
            assert_eq!(r.letters(), want, "turned by {turn}");
        }
    }
}

#[test]
fn an_empty_rack_has_no_letters() {
    let Some(mut ocr) = ocr() else { return };
    let r = ocr.find_rack(&scene(""), [1.0, 0.0], &OcrOptions::default());
    let r = r.unwrap().map(|r| r.letters());
    assert_eq!(r, None);
}

/// A camera frame through the C ABI: the sensor lies on its side, and the
/// phone may be held upright (90) or sideways (0).
#[test]
fn reads_a_camera_frame() {
    if std::env::var_os("ORT_DYLIB_PATH").is_none() {
        eprintln!("ORT_DYLIB_PATH not set: skipping");
        return;
    }
    let upright = seen(&scene("BERLINE"), 5.0);
    // Upright (x, y) is at (y, W - 1 - x) in the frame.
    let (w, h) = (H, W);
    let (mut y, mut u, mut v) = (vec![0u8; w * h], vec![0u8; w * h / 2], vec![0u8; w * h / 2]);
    for fy in 0..h {
        for fx in 0..w {
            let p: [f32; 3] = std::array::from_fn(|k| upright.at(W - 1 - fy, fx, k) as f32);
            y[fy * w + fx] = (16.0 + 0.257 * p[0] + 0.504 * p[1] + 0.098 * p[2]) as u8;
            if fx % 2 == 0 && fy % 2 == 0 {
                // Pixel stride 2, as on most phones.
                let o = fy / 2 * w + fx;
                u[o] = (128.0 - 0.148 * p[0] - 0.291 * p[1] + 0.439 * p[2]) as u8;
                v[o] = (128.0 + 0.439 * p[0] - 0.368 * p[1] - 0.071 * p[2]) as u8;
            }
        }
    }
    let model = std::fs::read(asset("cnn_ocr.onnx")).unwrap();
    let info = CString::new(std::fs::read_to_string(asset("cnn_ocr.json")).unwrap()).unwrap();
    unsafe {
        let ocr =
            ffi::scrabble_ocr_new(model.as_ptr(), model.len(), info.as_ptr(), std::ptr::null());
        for rotation in [90, 0] {
            let out = ffi::scrabble_ocr_find_rack_yuv420(
                ocr,
                y.as_ptr(),
                u.as_ptr(),
                v.as_ptr(),
                w as u32,
                h as u32,
                w as u32,
                w as u32,
                2,
                rotation,
            );
            let json: serde_json::Value =
                serde_json::from_str(CStr::from_ptr(out).to_str().unwrap()).unwrap();
            ffi::scrabble_ocr_string_free(out);
            assert_eq!(json["letters"], "BERLINE", "{json}");
            assert_eq!(json["probs"].as_array().unwrap().len(), 7);
            // First corner to second: the reader's right, up in the frame.
            let c: Vec<f64> = json["corners"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            assert!(c[3] < c[1] - 300.0, "{c:?}");
        }
        ffi::scrabble_ocr_free(ocr);
    }
}
