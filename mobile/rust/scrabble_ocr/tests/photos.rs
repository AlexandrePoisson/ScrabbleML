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
