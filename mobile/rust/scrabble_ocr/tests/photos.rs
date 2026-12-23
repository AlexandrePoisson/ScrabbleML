//! Grid detection on real photos (`pictures/` at the repository root):
//! the original test photo and six iPhone photos of another game, taken
//! from several angles, two of them with the board turned by 90°, and seven
//! Galaxy A40 photos of a game in progress, from the players' seats. The
//! expected corners were checked by eye on zoomed crops.

use std::path::Path;

use scrabble_ocr::detect::{detect_grid, DetectOptions};

const PHOTOS: [(&str, [f64; 8]); 14] = [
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
    (
        "A40_20261223_184101.jpeg",
        [584.2, 738.2, 1391.7, 866.9, 1042.0, 1865.4, 57.1, 1392.1],
    ),
    (
        "A40_20261223_185143.jpeg",
        [249.7, 542.2, 1196.1, 535.5, 1468.5, 1447.7, 60.4, 1504.2],
    ),
    (
        "A40_20261223_185148.jpeg",
        [207.6, 539.0, 1202.1, 500.5, 1333.6, 1551.4, 118.4, 1588.9],
    ),
    (
        "A40_20261223_185351.jpeg",
        [429.1, 612.1, 1233.7, 756.6, 1157.9, 1566.1, -5.2, 1285.7],
    ),
    (
        "A40_20261223_192101.jpeg",
        [241.9, 729.1, 1147.1, 681.8, 1571.3, 1478.9, 58.3, 1643.2],
    ),
    (
        "A40_20261223_192106.jpeg",
        [62.2, 1064.0, 734.0, 652.9, 1467.1, 1010.1, 930.5, 1777.3],
    ),
    (
        "A40_20261223_192113.jpeg",
        [257.7, 502.5, 1308.8, 491.5, 1388.3, 1611.8, 164.8, 1594.4],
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

/// Board reading on the labelled photos against `pictures/labels.json`: the
/// right orientation must be found (some photos show the board turned), and most squares read right. These photos are in the
/// model's training set, so this checks the pipeline, not the model's
/// accuracy on new photos.
#[cfg(feature = "onnx")]
#[test]
fn reads_the_photos_upright() {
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

/// A photo turned into a `w` x `h` camera frame in YUV 4:2:0
/// (semi-planar, interleaved U/V, as Android usually streams it), after an
/// optional move `m` (3x3, frame pixels). BT.601 video range, chroma
/// averaged over 2x2.
#[cfg(feature = "onnx")]
fn yuv_frame(
    photo: &scrabble_ocr::Img,
    w: usize,
    h: usize,
    m: Option<&[f64; 9]>,
) -> (Vec<u8>, Vec<u8>) {
    let mut small = scrabble_ocr::cv::resize(photo, w, h, scrabble_ocr::cv::Inter::Area);
    if let Some(m) = m {
        small = scrabble_ocr::cv::warp_perspective(&small, m, w, h).unwrap();
    }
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
    (yp, uv)
}

/// `scrabble_ocr_detect_yuv420` on a 720x1280 frame, as parsed JSON.
#[cfg(feature = "onnx")]
fn detect_frame(yp: &[u8], uv: &[u8], previous: Option<&[f64]>) -> serde_json::Value {
    use std::ffi::CStr;
    let (w, h) = (720u32, 1280u32);
    let prev = previous.map_or(std::ptr::null(), |p| p.as_ptr());
    let out = unsafe {
        scrabble_ocr::ffi::scrabble_ocr_detect_yuv420(
            yp.as_ptr(),
            uv.as_ptr(),
            uv.as_ptr().add(1),
            w,
            h,
            w,
            w,
            2,
            640,
            prev,
        )
    };
    let json = unsafe { CStr::from_ptr(out) }.to_str().unwrap().to_owned();
    unsafe { scrabble_ocr::ffi::scrabble_ocr_string_free(out) };
    serde_json::from_str(&json).unwrap()
}

fn corners_of(v: &serde_json::Value) -> Vec<f64> {
    v["corners"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// Max corner distance (same order), as a fraction of the top side.
fn corner_error(found: &[f64], expected: &[f64]) -> f64 {
    let size = ((expected[2] - expected[0]).powi(2) + (expected[3] - expected[1]).powi(2)).sqrt();
    (0..4)
        .map(|i| {
            ((found[2 * i] - expected[2 * i]).powi(2)
                + (found[2 * i + 1] - expected[2 * i + 1]).powi(2))
            .sqrt()
        })
        .fold(0.0, f64::max)
        / size
}

/// Live preview path: each photo as a 720x1280 frame, found at 640 px
/// without the fine pass. Corners within 2.5 % of the grid.
#[cfg(feature = "onnx")]
#[test]
fn finds_the_grid_in_yuv_preview_frames() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../pictures");
    let mut failures = Vec::new();
    for (name, e) in PHOTOS {
        let photo = scrabble_ocr::decode_image(&std::fs::read(dir.join(name)).unwrap()).unwrap();
        let (sx, sy) = (720.0 / photo.width as f64, 1280.0 / photo.height as f64);
        let expected: Vec<f64> = e
            .iter()
            .enumerate()
            .map(|(i, v)| v * if i % 2 == 0 { sx } else { sy })
            .collect();
        let (yp, uv) = yuv_frame(&photo, 720, 1280, None);
        let v = detect_frame(&yp, &uv, None);
        if v["ok"] != true {
            failures.push(format!("{name}: {v}"));
            continue;
        }
        let err = corner_error(&corners_of(&v), &expected);
        if err > 0.025 {
            failures.push(format!("{name}: off by {:.1} %", err * 100.0));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Tracking: a hand-held camera wobbles (up to 15 px and 1.5 degrees
/// between frames, 8 frames). The first frame is searched, the next ones followed from the
/// previous corners: they must be tracked (not searched again) and stay
/// within 6 % of the moved grid (a full search gets within 2.5 %; the
/// overlay only needs to follow the board, and the photo taken is searched
/// again at full resolution).
#[cfg(feature = "onnx")]
#[test]
fn follows_the_grid_from_frame_to_frame() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../pictures");
    let mut failures = Vec::new();
    let (mut t_search, mut n_search, mut t_track, mut n_track) = (0.0, 0, 0.0, 0);
    for (name, e) in PHOTOS {
        let photo = scrabble_ocr::decode_image(&std::fs::read(dir.join(name)).unwrap()).unwrap();
        let (sx, sy) = (720.0 / photo.width as f64, 1280.0 / photo.height as f64);
        let base: Vec<f64> = e
            .iter()
            .enumerate()
            .map(|(i, v)| v * if i % 2 == 0 { sx } else { sy })
            .collect();
        let mut previous: Option<Vec<f64>> = None;
        for k in 0..8 {
            let kf = k as f64;
            let (a, tx, ty) = (
                (1.5 * (0.9 * kf).sin()).to_radians(),
                12.0 * (1.1 * kf).sin(),
                10.0 * (0.8 * kf).cos() - 10.0,
            );
            let (cx, cy) = (360.0, 640.0);
            // Rotate by a about the centre, then shift.
            let (ca, sa) = (a.cos(), a.sin());
            let m = [
                ca,
                -sa,
                cx - ca * cx + sa * cy + tx,
                sa,
                ca,
                cy - sa * cx - ca * cy + ty,
                0.0,
                0.0,
                1.0,
            ];
            let expected: Vec<f64> = (0..4)
                .flat_map(|i| {
                    let (x, y) = (base[2 * i], base[2 * i + 1]);
                    [m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]]
                })
                .collect();
            let (yp, uv) = yuv_frame(&photo, 720, 1280, Some(&m));
            let v = detect_frame(&yp, &uv, previous.as_deref());
            if v["ok"] != true {
                failures.push(format!("{name} frame {k}: lost"));
                previous = None;
                continue;
            }
            let ms = v["micros"].as_f64().unwrap() / 1000.0;
            if v["tracked"] == true {
                t_track += ms;
                n_track += 1;
            } else {
                t_search += ms;
                n_search += 1;
                if k > 0 {
                    failures.push(format!("{name} frame {k}: searched again"));
                }
            }
            let c = corners_of(&v);
            let err = corner_error(&c, &expected);
            if err > 0.06 {
                failures.push(format!("{name} frame {k}: off by {:.1} %", err * 100.0));
                if std::env::var_os("DETECT_DEBUG").is_some() {
                    eprintln!("{name} {k}: found {c:.0?} expected {expected:.0?}");
                }
            }
            previous = Some(c);
        }
    }
    eprintln!(
        "full search {:.0} ms/frame ({n_search}), tracking {:.0} ms/frame ({n_track})",
        t_search / n_search.max(1) as f64,
        t_track / n_track.max(1) as f64
    );
    assert!(failures.is_empty(), "{failures:#?}");
}
