//! The plane of the tiles' faces, checked against a simulated camera.

use scrabble_ocr::pipeline::{lift_corners, order_points};

const W: usize = 3000;
const H: usize = 4000;

/// Image of the board point (x, y, z) in cells, z above the board, by a
/// camera above the point (7.5, 7.5) pushed back by `back` cells, `up` cells
/// high, aimed at the centre of the board turned by `turn` degrees.
fn camera(x: f64, y: f64, z: f64, back: f64, up: f64, turn: f64) -> [f64; 2] {
    let (s, c) = turn.to_radians().sin_cos();
    let (x, y) = (x - 7.5, y - 7.5);
    let (x, y) = (c * x - s * y, s * x + c * y);
    let d = back.hypot(up);
    let (sin, cos) = (up / d, back / d);
    // Camera axes: right = x, down, forward (towards the board's centre).
    let depth = d - y * cos - z * sin;
    let down = y * sin - z * cos;
    let f = 0.75 * H as f64;
    [
        W as f64 / 2.0 + f * x / depth,
        H as f64 / 2.0 + f * down / depth,
    ]
}

const GRID: [[f64; 2]; 4] = [[0.0, 0.0], [15.0, 0.0], [15.0, 15.0], [0.0, 15.0]];

#[test]
fn lifts_the_grid_to_the_tiles_faces() {
    for (back, up, turn) in [
        (0.1, 30.0, 0.0),
        (15.0, 25.0, 10.0),
        (22.0, 20.0, -30.0),
        (22.0, 20.0, 45.0),
        (15.0, 25.0, 180.0),
    ] {
        let at = |z: f64| GRID.map(|p| camera(p[0], p[1], z, back, up, turn));
        let (board, faces) = (at(0.0), at(0.25));
        let lifted = lift_corners(&board, W, H, 0.25).unwrap();
        for want in faces {
            let e = lifted
                .iter()
                .map(|p| (p[0] - want[0]).hypot(p[1] - want[1]))
                .fold(f64::INFINITY, f64::min);
            assert!(e < 1.0, "{back} {up} {turn}: {e:.1} px off");
        }
    }
}

#[test]
fn orders_the_corners_of_a_board_seen_at_45_degrees() {
    // x + y is the same for the left and top corners.
    let q = [
        [100.0, 500.0],
        [500.0, 100.0],
        [900.0, 500.0],
        [500.0, 900.0],
    ];
    let o = order_points(&q);
    for i in 0..4 {
        assert!(!o[..i].contains(&o[i]), "{o:?}");
        let (a, b, c) = (o[i], o[(i + 1) % 4], o[(i + 2) % 4]);
        let turn = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
        assert!(turn > 0.0, "not clockwise: {o:?}");
    }
}
