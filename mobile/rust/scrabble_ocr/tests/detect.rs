//! Grid detection on the test photo and on perspective-distorted copies of
//! it (rotation, tilt, scale, offset), checked against the hand-placed
//! corners.

use std::path::Path;

use scrabble_ocr::detect::{detect_grid, DetectOptions};
use scrabble_ocr::{cv, Img};

/// Hand-placed grid corners on fixtures/IMG_5002_1500.png (TL, TR, BR, BL).
const MANUAL: [[f64; 2]; 4] = [
    [91.0, 300.0],
    [821.0, 301.0],
    [842.0, 1044.0],
    [59.0, 1039.0],
];

fn photo() -> Img {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/IMG_5002_1500.png");
    let rgb = image::open(p).unwrap().to_rgb8();
    let (w, h) = rgb.dimensions();
    Img::from_raw(w as usize, h as usize, 3, rgb.into_raw())
}

fn apply(m: &[f64; 9], p: [f64; 2]) -> [f64; 2] {
    let z = m[6] * p[0] + m[7] * p[1] + m[8];
    [
        (m[0] * p[0] + m[1] * p[1] + m[2]) / z,
        (m[3] * p[0] + m[4] * p[1] + m[5]) / z,
    ]
}

/// Max distance between detected and expected corners, as a fraction of
/// the grid's width. Detected corners are matched to the closest expected.
fn error(found: &[[f64; 2]; 4], expected: &[[f64; 2]; 4]) -> f64 {
    let d = |a: [f64; 2], b: [f64; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
    let size = d(expected[0], expected[1]).max(d(expected[0], expected[3]));
    expected
        .iter()
        .map(|e| {
            found
                .iter()
                .map(|f| d(*f, *e))
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0.0, f64::max)
        / size
}

#[test]
fn finds_the_grid_on_the_test_photo() {
    let det = detect_grid(&photo(), &DetectOptions::default()).expect("board not found");
    let e = error(&det.corners, &MANUAL);
    assert!(
        e < 0.01,
        "corners {:?} off by {:.1} % of the grid",
        det.corners,
        e * 100.0
    );
}

#[test]
fn finds_the_grid_on_distorted_photos() {
    let src = photo();
    let (w, h) = (src.width as f32, src.height as f32);
    // (rotation in degrees, horizontal tilt, vertical tilt, scale)
    let cases: [(f32, f32, f32, f32); 8] = [
        (0.0, 0.0, 0.0, 0.8),
        (8.0, 0.0, 0.0, 0.8),
        (-12.0, 0.0, 0.0, 0.75),
        (0.0, 0.12, 0.0, 0.8),
        (0.0, 0.0, 0.15, 0.8),
        (5.0, -0.1, 0.1, 0.75),
        (-6.0, 0.08, -0.12, 0.7),
        (90.0, 0.0, 0.05, 0.8),
    ];
    let mut failures = Vec::new();
    for (i, &(rot, tx, ty, scale)) in cases.iter().enumerate() {
        // Destination: the photo corners moved inward by the tilt, then
        // rotated and scaled around the centre.
        let (cx, cy) = (w / 2.0, h / 2.0);
        let base = [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]];
        // Keystone: top edge narrower (tx > 0), left edge shorter (ty > 0).
        let tilt = |p: [f32; 2]| -> [f32; 2] {
            let u = p[0] / w - 0.5;
            let v = p[1] / h - 0.5;
            [
                cx + (p[0] - cx) * (1.0 - tx * (0.5 - v)),
                cy + (p[1] - cy) * (1.0 - ty * (0.5 - u)),
            ]
        };
        let (s, c) = rot.to_radians().sin_cos();
        let dst: [[f32; 2]; 4] = std::array::from_fn(|k| {
            let p = tilt(base[k]);
            let (x, y) = ((p[0] - cx) * scale, (p[1] - cy) * scale);
            [cx + x * c - y * s, cy + x * s + y * c]
        });
        let src_pts: [[f32; 2]; 4] = base;
        let m = cv::get_perspective_transform(&src_pts, &dst).unwrap();
        let warped = cv::warp_perspective(&src, &m, src.width, src.height).unwrap();
        let expected: [[f64; 2]; 4] = std::array::from_fn(|k| apply(&m, MANUAL[k]));
        match detect_grid(&warped, &DetectOptions::default()) {
            Some(d) => {
                let e = error(&d.corners, &expected);
                if std::env::var_os("DETECT_DEBUG").is_some() {
                    eprintln!(
                        "case {i}: found {:?} expected {:?} score {:.1}",
                        d.corners, expected, d.score
                    );
                    let out = std::env::temp_dir().join(format!("detect_case{i}.png"));
                    image::RgbImage::from_raw(
                        warped.width as u32,
                        warped.height as u32,
                        warped.data.clone(),
                    )
                    .unwrap()
                    .save(out)
                    .unwrap();
                }
                if e > 0.015 {
                    failures.push(format!("case {i}: off by {:.1} %", e * 100.0));
                }
            }
            None => {
                if std::env::var_os("DETECT_DEBUG").is_some() {
                    let out = std::env::temp_dir().join(format!("detect_case{i}.png"));
                    image::RgbImage::from_raw(
                        warped.width as u32,
                        warped.height as u32,
                        warped.data.clone(),
                    )
                    .unwrap()
                    .save(out)
                    .unwrap();
                }
                failures.push(format!("case {i}: not found"))
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// Views from a player's seat: strong perspective, board turned by up to 45
/// degrees, a corner of the grid just out of the picture.
#[test]
fn finds_the_grid_on_slanted_views() {
    let src = photo();
    let (w, h) = (src.width, src.height);
    // Where the four corners of the grid land.
    let cases: [[[f64; 2]; 4]; 4] = [
        [
            [250.0, 420.0],
            [640.0, 415.0],
            [800.0, 850.0],
            [60.0, 870.0],
        ],
        [
            [420.0, 380.0],
            [820.0, 560.0],
            [430.0, 960.0],
            [40.0, 640.0],
        ],
        [
            [330.0, 480.0],
            [790.0, 560.0],
            [590.0, 1100.0],
            [30.0, 830.0],
        ],
        [
            [130.0, 480.0],
            [620.0, 455.0],
            [848.0, 880.0],
            [30.0, 970.0],
        ],
    ];
    for (i, expected) in cases.iter().enumerate() {
        let f = |q: &[[f64; 2]; 4]| q.map(|p| [p[0] as f32, p[1] as f32]);
        let m = cv::get_perspective_transform(&f(&MANUAL), &f(expected)).unwrap();
        let view = cv::warp_perspective(&src, &m, w, h).unwrap();
        for (work_side, fine_side) in [(800, Some(1600)), (640, None)] {
            let opts = DetectOptions {
                work_side,
                fine_side,
            };
            let d = detect_grid(&view, &opts)
                .unwrap_or_else(|| panic!("view {i} at {work_side} px: board not found"));
            let e = error(&d.corners, expected);
            assert!(
                e < 0.015,
                "view {i} at {work_side} px: off by {:.1} %",
                e * 100.0
            );
        }
    }
}
