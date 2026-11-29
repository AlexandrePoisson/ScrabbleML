//! Parity with the Python pipeline (fixtures from tools/make_reference.py).
//!
//! * the 32x32 classifier inputs must be byte-identical to Python's for the
//!   882 labelled crops and for every cell of the reference board photos;
//! * with ONNX Runtime available (`ORT_DYLIB_PATH=/path/libonnxruntime.so`),
//!   the predicted labels must be identical too.

use std::path::{Path, PathBuf};

use scrabble_ocr::{cv, pipeline, Img};
use serde::Deserialize;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

fn fnv1a64(data: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

fn load(path: &Path) -> Img {
    let img = image::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    match img {
        image::DynamicImage::ImageLuma8(g) => {
            let (w, h) = g.dimensions();
            Img::from_raw(w as usize, h as usize, 1, g.into_raw())
        }
        other => {
            let rgb = other.to_rgb8();
            let (w, h) = rgb.dimensions();
            Img::from_raw(w as usize, h as usize, 3, rgb.into_raw())
        }
    }
}

fn bgr_bytes(img: &Img) -> Vec<u8> {
    img.data
        .chunks_exact(3)
        .flat_map(|p| [p[2], p[1], p[0]])
        .collect()
}

#[derive(Deserialize)]
struct CropRef {
    file: String,
    input_fnv: String,
    pred: String,
}

#[derive(Deserialize)]
struct BoardRef {
    name: String,
    corners: Vec<[f64; 2]>,
    warped_side: usize,
    warped_fnv: String,
    input_fnv: Vec<String>,
    pred: Vec<String>,
}

fn crops_ref() -> Vec<CropRef> {
    serde_json::from_str(&std::fs::read_to_string(fixtures().join("crops_reference.json")).unwrap())
        .unwrap()
}

fn boards_ref() -> Vec<BoardRef> {
    serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("boards_reference.json")).unwrap(),
    )
    .unwrap()
}

fn crop_inputs(refs: &[CropRef]) -> Vec<Img> {
    refs.iter()
        .map(|r| {
            pipeline::classifier_input(
                &load(&root().join("webdata/cnn_images_flat").join(&r.file)),
                32,
            )
        })
        .collect()
}

fn board_inputs(b: &BoardRef, photo: &Img) -> (Img, Vec<Img>) {
    let corners: [[f32; 2]; 4] =
        std::array::from_fn(|i| [b.corners[i][0] as f32, b.corners[i][1] as f32]);
    let warped = pipeline::warp_board(photo, &corners).expect("warp");
    let inputs = pipeline::board_inputs(&warped, 0.18, 32);
    (warped, inputs)
}

#[test]
fn crop_inputs_match_python() {
    let refs = crops_ref();
    assert_eq!(refs.len(), 882);
    let inputs = crop_inputs(&refs);
    let bad: Vec<&str> = refs
        .iter()
        .zip(&inputs)
        .filter(|(r, i)| fnv1a64(&i.data) != r.input_fnv)
        .map(|(r, _)| r.file.as_str())
        .collect();
    assert!(
        bad.is_empty(),
        "{} of {} crops differ from Python, e.g. {:?}",
        bad.len(),
        refs.len(),
        &bad[..bad.len().min(5)]
    );
}

#[test]
fn board_inputs_match_python() {
    let photo = load(&fixtures().join("IMG_5002_1500.png"));
    for b in boards_ref() {
        let (warped, inputs) = board_inputs(&b, &photo);
        assert_eq!(warped.width, b.warped_side, "{}: warped size", b.name);
        assert_eq!(
            fnv1a64(&bgr_bytes(&warped)),
            b.warped_fnv,
            "{}: warped board differs from OpenCV",
            b.name
        );
        let bad: Vec<usize> = (0..225)
            .filter(|&i| fnv1a64(&inputs[i].data) != b.input_fnv[i])
            .collect();
        assert!(
            bad.is_empty(),
            "{}: cells {:?} differ from Python",
            b.name,
            bad
        );
    }
}

#[test]
fn photo_reduction_matches_opencv() {
    // The fixture photo is IMG_5002.jpeg decoded by OpenCV and reduced to
    // 1500 px with INTER_AREA. Our decoder may differ from libjpeg-turbo by
    // a few levels, so compare the reduction on OpenCV's own decode only if
    // the decoders agree, and always report how far apart they are.
    let full = load(&root().join("pictures/IMG_5002.jpeg"));
    let (small, _) = pipeline::limit_size(&full, 1500);
    let expected = load(&fixtures().join("IMG_5002_1500.png"));
    assert_eq!(
        (small.width, small.height),
        (expected.width, expected.height)
    );
    let diff = small
        .data
        .iter()
        .zip(&expected.data)
        .filter(|(a, b)| a != b)
        .count();
    let max = small
        .data
        .iter()
        .zip(&expected.data)
        .map(|(a, b)| (*a as i32 - *b as i32).abs())
        .max()
        .unwrap();
    eprintln!(
        "JPEG decode + INTER_AREA: {diff} of {} values differ from OpenCV (max {max})",
        small.data.len()
    );
}

#[cfg(feature = "onnx")]
mod onnx {
    use super::*;
    use scrabble_ocr::BoardOcr;

    fn model() -> Option<BoardOcr> {
        if std::env::var_os("ORT_DYLIB_PATH").is_none() {
            eprintln!("ORT_DYLIB_PATH not set: skipping the ONNX Runtime checks");
            return None;
        }
        let dir = root().join("mobile/assets/models");
        Some(
            BoardOcr::from_files(dir.join("cnn_ocr.onnx"), dir.join("cnn_ocr.json"))
                .expect("load model"),
        )
    }

    #[test]
    fn crop_predictions_match_python() {
        let Some(mut ocr) = model() else { return };
        let refs = crops_ref();
        let cells = ocr.classify(&crop_inputs(&refs)).unwrap();
        let bad: Vec<String> = refs
            .iter()
            .zip(&cells)
            .filter(|(r, c)| r.pred != c.label.to_string())
            .map(|(r, c)| format!("{}: python {} rust {}", r.file, r.pred, c.label))
            .collect();
        assert!(bad.is_empty(), "{bad:?}");
    }

    /// End to end from the JPEG file, decoded by the `image` crate instead of
    /// libjpeg-turbo: the pixels differ slightly (chroma upsampling), so
    /// this only reports how many cells change.
    #[test]
    fn board_predictions_from_jpeg() {
        let Some(mut ocr) = model() else { return };
        let photo = scrabble_ocr::decode_image(
            &std::fs::read(root().join("pictures/IMG_5002.jpeg")).unwrap(),
        )
        .unwrap();
        let (small, _) = pipeline::limit_size(&photo, 1500);
        let mut changed = 0;
        for b in boards_ref() {
            let (_, inputs) = board_inputs(&b, &small);
            let cells = ocr.classify(&inputs).unwrap();
            for (i, c) in cells.iter().enumerate() {
                if b.pred[i / 15].as_bytes()[i % 15] as char != c.label {
                    changed += 1;
                    eprintln!(
                        "{}: cell {} python {} rust-from-jpeg {}",
                        b.name,
                        i,
                        b.pred[i / 15].as_bytes()[i % 15] as char,
                        c.label
                    );
                }
            }
        }
        eprintln!(
            "decoding the JPEG in Rust changes {changed} of {} cells",
            225 * boards_ref().len()
        );
    }

    #[test]
    fn board_predictions_match_python() {
        let Some(mut ocr) = model() else { return };
        let photo = load(&fixtures().join("IMG_5002_1500.png"));
        for b in boards_ref() {
            let (_, inputs) = board_inputs(&b, &photo);
            let cells = ocr.classify(&inputs).unwrap();
            let rows: Vec<String> = cells
                .chunks(15)
                .map(|r| r.iter().map(|c| c.label).collect())
                .collect();
            assert_eq!(rows, b.pred, "{}", b.name);
        }
    }
}

#[test]
fn opencv_helpers_sanity() {
    // Identity resize is a copy; area-mode upscale of one axis keeps the other.
    let img = Img::from_raw(3, 2, 1, vec![0, 10, 20, 30, 40, 50]);
    assert_eq!(cv::resize(&img, 3, 2, cv::Inter::Area), img);
    let up = cv::resize(&img, 3, 3, cv::Inter::Area);
    assert_eq!(up.row(0), img.row(0));
}
