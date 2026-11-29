//! Grid detection on real photos (`pictures/` at the repository root):
//! the original test photo and six iPhone photos of another game, taken
//! from several angles, two of them with the board turned by 90°. The
//! expected corners were checked by eye on zoomed crops.

use std::path::Path;

use scrabble_ocr::detect::{detect_grid, DetectOptions};

const PHOTOS: [(&str, [f64; 8]); 7] = [
    (
        "IMG_5002.jpeg",
        [126.8, 407.7, 1100.3, 406.8, 1135.9, 1405.4, 81.6, 1393.7],
    ),
    (
        "IMG_5161.jpeg",
        [90.1, 334.7, 1064.6, 315.4, 1120.0, 1291.3, 93.7, 1321.2],
    ),
    (
        "IMG_5164.jpeg",
        [83.3, 615.0, 1049.3, 610.6, 1033.5, 1595.1, 79.0, 1558.6],
    ),
    (
        "IMG_5165.jpeg",
        [118.9, 651.4, 1033.0, 659.6, 1027.9, 1561.4, 120.9, 1575.8],
    ),
    (
        "IMG_5178.jpeg",
        [165.9, 572.6, 1047.0, 558.6, 1096.8, 1460.1, 154.0, 1478.1],
    ),
    (
        "IMG_5179.jpeg",
        [208.3, 919.9, 938.3, 901.1, 1061.6, 1696.1, 150.8, 1727.2],
    ),
    (
        "IMG_5181.jpeg",
        [153.6, 608.4, 934.2, 613.7, 999.3, 1369.5, 244.2, 1536.9],
    ),
];

#[test]
fn finds_the_grid_on_real_photos() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../pictures");
    let mut failures = Vec::new();
    for (name, e) in PHOTOS {
        let photo = scrabble_ocr::decode_image(&std::fs::read(dir.join(name)).unwrap()).unwrap();
        let expected: [[f64; 2]; 4] = std::array::from_fn(|i| [e[2 * i], e[2 * i + 1]]);
        let size = ((expected[1][0] - expected[0][0]).powi(2)
            + (expected[1][1] - expected[0][1]).powi(2))
        .sqrt();
        match detect_grid(&photo, &DetectOptions::default()) {
            None => failures.push(format!("{name}: no board")),
            Some(d) => {
                // Same order (clockwise from the top-left), within 1 % of the grid.
                let err = (0..4)
                    .map(|i| {
                        ((d.corners[i][0] - expected[i][0]).powi(2)
                            + (d.corners[i][1] - expected[i][1]).powi(2))
                        .sqrt()
                    })
                    .fold(0.0, f64::max);
                if err > 0.01 * size {
                    failures.push(format!("{name}: {:?} off by {err:.1} px", d.corners));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Board reading on the iPhone photos against `pictures/labels.json`: the
/// right orientation must be found (two photos show the board turned by a
/// quarter turn), and most squares read right. These photos are in the
/// model's training set, so this checks the pipeline, not the model's
/// accuracy on new photos.
#[cfg(feature = "onnx")]
#[test]
fn reads_the_iphone_photos_upright() {
    use scrabble_ocr::{BoardOcr, OcrOptions};
    if std::env::var_os("ORT_DYLIB_PATH").is_none() {
        eprintln!("ORT_DYLIB_PATH not set: skipping");
        return;
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let models = root.join("mobile/assets/models");
    let mut ocr =
        BoardOcr::from_files(models.join("cnn_ocr.onnx"), models.join("cnn_ocr.json")).unwrap();
    let labels: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("pictures/labels.json")).unwrap())
            .unwrap();
    for p in labels["photos"].as_array().unwrap() {
        let file = p["file"].as_str().unwrap();
        let truth: Vec<&str> = labels["games"][p["game"].as_str().unwrap()]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r.as_str().unwrap())
            .collect();
        let c: Vec<f64> = p["corners"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let corners = std::array::from_fn(|i| [c[2 * i], c[2 * i + 1]]);
        let photo =
            scrabble_ocr::decode_image(&std::fs::read(root.join("pictures").join(file)).unwrap())
                .unwrap();
        let reading = ocr
            .recognize(&photo, &corners, &OcrOptions::default())
            .unwrap();
        let text = reading.to_board_string();
        let right = text
            .lines()
            .zip(&truth)
            .map(|(a, b)| a.chars().zip(b.chars()).filter(|(x, y)| x == y).count())
            .sum::<usize>();
        eprintln!(
            "{file}: {} quarter turn(s), {right}/225 squares right",
            reading.quarter_turns
        );
        assert!(right >= 215, "{file}: {right}/225 right\n{text}");
    }
}

/// Live preview path: each photo reduced to a 720x1280 camera frame,
/// converted to YUV 4:2:0 (semi-planar, as Android usually streams it),
/// then found by `scrabble_ocr_detect_yuv420` at 640 px without the fine
/// pass. Corners within 2.5 % of the grid.
#[cfg(feature = "onnx")]
#[test]
fn finds_the_grid_in_yuv_preview_frames() {
    use std::ffi::CStr;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../pictures");
    let mut failures = Vec::new();
    let mut worst_ms = 0.0f64;
    for (name, e) in PHOTOS {
        let photo = scrabble_ocr::decode_image(&std::fs::read(dir.join(name)).unwrap()).unwrap();
        let (w, h) = (720usize, 1280usize);
        let small = scrabble_ocr::cv::resize(&photo, w, h, scrabble_ocr::cv::Inter::Area);
        let (sx, sy) = (
            w as f64 / photo.width as f64,
            h as f64 / photo.height as f64,
        );
        // BT.601 video range, chroma averaged over 2x2, interleaved U/V.
        let mut yp = vec![0u8; w * h];
        let mut uv = vec![0u8; w * h / 2];
        for y in 0..h {
            for x in 0..w {
                let p = &small.data[(y * w + x) * 3..][..3];
                let (r, g, b) = (p[0] as f32, p[1] as f32, p[2] as f32);
                yp[y * w + x] = (16.0 + 0.257 * r + 0.504 * g + 0.098 * b).round() as u8;
            }
        }
        for y in 0..h / 2 {
            for x in 0..w / 2 {
                let (mut r, mut g, mut b) = (0.0, 0.0, 0.0);
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let p = &small.data[((2 * y + dy) * w + 2 * x + dx) * 3..][..3];
                    r += p[0] as f32 / 4.0;
                    g += p[1] as f32 / 4.0;
                    b += p[2] as f32 / 4.0;
                }
                uv[y * w + 2 * x] = (128.0 - 0.148 * r - 0.291 * g + 0.439 * b).round() as u8;
                uv[y * w + 2 * x + 1] = (128.0 + 0.439 * r - 0.368 * g - 0.071 * b).round() as u8;
            }
        }
        let out = unsafe {
            scrabble_ocr::ffi::scrabble_ocr_detect_yuv420(
                yp.as_ptr(),
                uv.as_ptr(),
                uv.as_ptr().add(1),
                w as u32,
                h as u32,
                w as u32,
                w as u32,
                2,
                640,
            )
        };
        let json = unsafe { CStr::from_ptr(out) }.to_str().unwrap().to_owned();
        unsafe { scrabble_ocr::ffi::scrabble_ocr_string_free(out) };
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        if v["ok"] != true {
            failures.push(format!("{name}: {json}"));
            continue;
        }
        worst_ms = worst_ms.max(v["micros"].as_f64().unwrap() / 1000.0);
        let c: Vec<f64> = v["corners"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let size = ((e[2] - e[0]).powi(2) + (e[3] - e[1]).powi(2)).sqrt();
        let err = (0..4)
            .map(|i| {
                ((c[2 * i] / sx - e[2 * i]).powi(2) + (c[2 * i + 1] / sy - e[2 * i + 1]).powi(2))
                    .sqrt()
            })
            .fold(0.0, f64::max);
        if err > 0.025 * size {
            failures.push(format!("{name}: {c:?} off by {err:.1} px"));
        }
    }
    eprintln!("slowest preview frame: {worst_ms:.0} ms");
    assert!(failures.is_empty(), "{failures:#?}");
}
