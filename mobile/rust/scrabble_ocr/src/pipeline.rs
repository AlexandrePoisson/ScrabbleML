//! The board pipeline of `src/scrabble/ocr.py` and the web app
//! (`/api/warp` then `/api/extract` with the CNN engine):
//!
//! 1. (phone only) reduce the photo so its longest side is at most
//!    `max_side` pixels (`cv2.INTER_AREA`);
//! 2. order the 4 corners and warp the board to a `maxWidth x maxHeight`
//!    image, then stretch it to a square (`cv2.INTER_AREA`);
//! 3. cut 15x15 cells (`_slice_board_grid`, `inner_margin` = 0.18);
//! 4. per cell: gray, CLAHE(2, 8x8), Gaussian 3x3, cubic x2
//!    (`_prep_cell_image`);
//! 5. CNN input: Pillow bilinear resize to 32x32 (`cnn_ocr.tensor_from_array`).

use crate::cv::{self, Inter};
use crate::image::Img;
use crate::pil;

pub const BOARD_SIZE: usize = 15;

/// `_order_points`: top-left, top-right, bottom-right, bottom-left, with the
/// same float32 sums/differences and first-minimum tie breaking as numpy.
/// On a board seen at about 45 degrees, that rule picks the same point twice;
/// the corners are then taken clockwise from the one with the smallest x + y.
pub fn order_points(pts: &[[f32; 2]; 4]) -> [[f32; 2]; 4] {
    let argmin = |v: &[f32; 4]| (0..4).fold(0, |b, i| if v[i] < v[b] { i } else { b });
    let argmax = |v: &[f32; 4]| (0..4).fold(0, |b, i| if v[i] > v[b] { i } else { b });
    let s: [f32; 4] = std::array::from_fn(|i| pts[i][0] + pts[i][1]);
    let d: [f32; 4] = std::array::from_fn(|i| pts[i][1] - pts[i][0]);
    let order = [argmin(&s), argmin(&d), argmax(&s), argmax(&d)];
    if (0..4).all(|i| order.contains(&i)) {
        return order.map(|i| pts[i]);
    }
    let cx = pts.iter().map(|p| p[0]).sum::<f32>() / 4.0;
    let cy = pts.iter().map(|p| p[1]).sum::<f32>() / 4.0;
    let mut turn = [0, 1, 2, 3];
    turn.sort_by(|&a, &b| {
        let angle = |i: usize| (pts[i][1] - cy).atan2(pts[i][0] - cx);
        angle(a).total_cmp(&angle(b))
    });
    let first = turn.iter().position(|&i| i == order[0]).unwrap_or(0);
    std::array::from_fn(|k| pts[turn[(first + k) % 4]])
}

/// Focal length of a phone's main camera, as a share of the photo's longest
/// side (26 mm equivalent: 26 / 34.6 for a 4:3 sensor).
const FOCAL: f64 = 0.75;

/// Corners of the plane of the tiles' faces, `height` cells above the board.
///
/// The letters are printed on top of tiles about 5 mm thick: seen at an angle
/// they stand away from their square, by up to half a cell on the far rows.
/// The grid's homography gives the pose of the board (pinhole camera, focal
/// length [`FOCAL`], optical axis at the centre of the photo); moving the
/// plane along its normal gives where a grid drawn on the tiles would be.
/// `corners` in any order, in the pixels of a `width` x `height` photo.
/// `None` when the corners do not describe a board seen from above.
pub fn lift_corners(
    corners: &[[f64; 2]; 4],
    width: usize,
    height: usize,
    lift: f64,
) -> Option<[[f64; 2]; 4]> {
    let (cx, cy) = (width as f64 / 2.0, height as f64 / 2.0);
    let f = FOCAL * width.max(height) as f64;
    let rect = order_points(&corners.map(|c| [c[0] as f32, c[1] as f32]));
    // Grid (0..15) to normalised camera coordinates.
    let n = BOARD_SIZE as f32;
    let m = cv::get_perspective_transform(
        &[[0.0, 0.0], [n, 0.0], [n, n], [0.0, n]],
        &rect.map(|p| {
            [
                ((p[0] as f64 - cx) / f) as f32,
                ((p[1] as f64 - cy) / f) as f32,
            ]
        }),
    )?;
    let column = |k: usize| [m[k], m[k + 3], m[k + 6]];
    let (u, v, t) = (column(0), column(1), column(2));
    let norm = |a: [f64; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let cell = (norm(u) * norm(v)).sqrt();
    let mut up = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let len = norm(up);
    if len <= 0.0 || !len.is_finite() {
        return None;
    }
    // Towards the camera, which is at the origin.
    let away = up[0] * t[0] + up[1] * t[1] + up[2] * t[2] > 0.0;
    let k = lift * cell / len * if away { -1.0 } else { 1.0 };
    up = up.map(|x| x * k);
    let size = BOARD_SIZE as f64;
    let mut out = [[0.0; 2]; 4];
    for (q, (a, b)) in out
        .iter_mut()
        .zip([(0.0, 0.0), (size, 0.0), (size, size), (0.0, size)])
    {
        let p: [f64; 3] = std::array::from_fn(|i| a * u[i] + b * v[i] + t[i] + up[i]);
        if p[2] <= 0.0 {
            return None;
        }
        *q = [cx + f * p[0] / p[2], cy + f * p[1] / p[2]];
    }
    Some(out)
}

fn norm32(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}

/// Reduce `img` so that its longest side is at most `max_side`
/// (`cv2.resize(img, (int(w*s), int(h*s)), INTER_AREA)`); returns the image
/// and the scale applied to coordinates.
pub fn limit_size(img: &Img, max_side: usize) -> (Img, f64) {
    let (w, h) = (img.width, img.height);
    if w.max(h) <= max_side {
        return (img.clone(), 1.0);
    }
    let s = max_side as f64 / w.max(h) as f64;
    let nw = (w as f64 * s) as usize;
    let nh = (h as f64 * s) as usize;
    (cv::resize(img, nw.max(1), nh.max(1), Inter::Area), s)
}

/// Warp the quadrilateral `corners` (any order, pixel coordinates in
/// `img`) to a square top-down view of the board, exactly like the web
/// app's `/api/warp`.
pub fn warp_board(img: &Img, corners: &[[f32; 2]; 4]) -> Option<Img> {
    let rect = order_points(corners);
    let [tl, tr, br, bl] = rect;
    let max_w = norm32(br, bl).max(norm32(tr, tl)) as i64;
    let max_h = norm32(tr, br).max(norm32(tl, bl)) as i64;
    if max_w < BOARD_SIZE as i64 || max_h < BOARD_SIZE as i64 {
        return None;
    }
    let (wf, hf) = ((max_w - 1) as f32, (max_h - 1) as f32);
    let dst = [[0.0, 0.0], [wf, 0.0], [wf, hf], [0.0, hf]];
    let m = cv::get_perspective_transform(&rect, &dst)?;
    let warped = cv::warp_perspective(img, &m, max_w as usize, max_h as usize)?;
    let side = max_w.max(max_h) as usize;
    Some(cv::resize(&warped, side, side, Inter::Area))
}

/// `_edges_for_grid`: `int(round(i * (length / 15)))` with Python's
/// round-half-to-even.
pub fn grid_edges(length: usize) -> Vec<usize> {
    let step = length as f64 / BOARD_SIZE as f64;
    (0..=BOARD_SIZE)
        .map(|i| (i as f64 * step).round_ties_even() as usize)
        .collect()
}

/// `_slice_board_grid(img, 15, inner_margin, outer_margin=0)`: row-major
/// 225 crops.
pub fn slice_grid(board: &Img, inner_margin: f64) -> Vec<Img> {
    let ye = grid_edges(board.height);
    let xe = grid_edges(board.width);
    let mut cells = Vec::with_capacity(BOARD_SIZE * BOARD_SIZE);
    for r in 0..BOARD_SIZE {
        for c in 0..BOARD_SIZE {
            let cell = board.crop(xe[c], ye[r], xe[c + 1], ye[r + 1]);
            let mh = (cell.height as f64 * inner_margin) as usize;
            let mw = (cell.width as f64 * inner_margin) as usize;
            let y1 = mh.max(cell.height.saturating_sub(mh));
            let x1 = mw.max(cell.width.saturating_sub(mw));
            cells.push(cell.crop(mw, mh, x1, y1));
        }
    }
    cells
}

/// `_prep_cell_image(cell)` with the defaults used by the CNN engine (no
/// binarization, no blob isolation).
pub fn prep_cell(cell: &Img) -> Img {
    let gray = cv::rgb_to_gray(cell);
    let eq = cv::clahe(&gray, 2.0, 8, 8);
    let blur = cv::gaussian_blur3(&eq);
    cv::resize(&blur, blur.width * 2, blur.height * 2, Inter::Cubic)
}

/// `cnn_ocr.tensor_from_array` up to the uint8 image: Pillow grayscale and
/// bilinear resize to `size x size`.
pub fn classifier_input(img: &Img, size: usize) -> Img {
    pil::resize_bilinear(&pil::rgb_to_l(img), size, size)
}

/// 32x32 classifier inputs for the 225 cells of a warped board.
pub fn board_inputs(board: &Img, inner_margin: f64, size: usize) -> Vec<Img> {
    slice_grid(board, inner_margin)
        .iter()
        .map(|c| classifier_input(&prep_cell(c), size))
        .collect()
}

/// Share of the pixels of an RGB cell crop that look like a tile: light
/// (HSV value > 140) and nearly grey (saturation < 100), as in
/// `photo_dataset.occupied`. The board's squares are coloured, the tiles
/// beige: on the 7 photos of `pictures/` tiles score 0.60 or more, empty
/// squares (premium ones included) 0.27 or less.
pub fn tile_fraction(cell: &Img) -> f32 {
    let n = cell.width * cell.height;
    if n == 0 || cell.channels < 3 {
        return 0.0;
    }
    let light = cell
        .data
        .chunks_exact(cell.channels)
        .filter(|p| {
            let max = p[0].max(p[1]).max(p[2]) as u32;
            let min = p[0].min(p[1]).min(p[2]) as u32;
            max > 140 && (max - min) * 255 < 100 * max
        })
        .count();
    light as f32 / n as f32
}

/// [`tile_fraction`] of the 225 cells of a warped board.
pub fn board_tile_fractions(board: &Img, inner_margin: f64) -> Vec<f32> {
    slice_grid(board, inner_margin)
        .iter()
        .map(tile_fraction)
        .collect()
}

// ---------------------------------------------------------------------------
// Rack
// ---------------------------------------------------------------------------

/// Warp the quadrilateral around the rack tiles to a straight strip
/// (`maxWidth x maxHeight`, no square stretch).
pub fn warp_rack(img: &Img, corners: &[[f32; 2]; 4]) -> Option<Img> {
    let rect = order_points(corners);
    let [tl, tr, br, bl] = rect;
    let max_w = norm32(br, bl).max(norm32(tr, tl)) as i64;
    let max_h = norm32(tr, br).max(norm32(tl, bl)) as i64;
    if max_w < 8 || max_h < 4 {
        return None;
    }
    let (wf, hf) = ((max_w - 1) as f32, (max_h - 1) as f32);
    let dst = [[0.0, 0.0], [wf, 0.0], [wf, hf], [0.0, hf]];
    let m = cv::get_perspective_transform(&rect, &dst)?;
    cv::warp_perspective(img, &m, max_w as usize, max_h as usize)
}

#[allow(clippy::needless_range_loop)]
/// Otsu threshold of a histogram of `n` values in 0..=255.
fn otsu(values: &[u8]) -> u8 {
    let mut hist = [0f64; 256];
    for &v in values {
        hist[v as usize] += 1.0;
    }
    let total = values.len() as f64;
    let sum_all: f64 = hist.iter().enumerate().map(|(i, h)| i as f64 * h).sum();
    let (mut w0, mut sum0, mut best, mut best_t) = (0.0, 0.0, -1.0, 0u8);
    for t in 0..256 {
        w0 += hist[t];
        if w0 == 0.0 {
            continue;
        }
        let w1 = total - w0;
        if w1 == 0.0 {
            break;
        }
        sum0 += t as f64 * hist[t];
        let m0 = sum0 / w0;
        let m1 = (sum_all - sum0) / w1;
        let between = w0 * w1 * (m0 - m1) * (m0 - m1);
        if between > best {
            best = between;
            best_t = t as u8;
        }
    }
    best_t
}

/// Horizontal extents `[x0, x1)` of the tiles in a straightened rack strip.
///
/// Tiles are much lighter than the rack, so the columns are split into
/// light and dark with Otsu on the column means, and runs of light columns
/// at least `0.45 * height` wide are tiles (a run about twice as wide as
/// the others is split, for touching tiles). If that finds nothing
/// sensible, the strip is cut into `slots` equal parts.
pub fn rack_tile_spans(strip: &Img, slots: usize) -> Vec<(usize, usize)> {
    let gray = cv::rgb_to_gray(strip);
    let (w, h) = (gray.width, gray.height);
    // Ignore the top and bottom 15 %, where the rack lips show.
    let (y0, y1) = (h * 15 / 100, h - h * 15 / 100);
    let cols: Vec<u8> = (0..w)
        .map(|x| {
            let s: u32 = (y0..y1).map(|y| gray.data[y * w + x] as u32).sum();
            (s / (y1 - y0).max(1) as u32) as u8
        })
        .collect();
    let t = otsu(&cols);
    let mut runs = Vec::new();
    let mut start = None;
    for (x, &v) in cols.iter().enumerate().chain(std::iter::once((w, &0u8))) {
        match (v > t, start) {
            (true, None) => start = Some(x),
            (false, Some(s)) => {
                runs.push((s, x));
                start = None;
            }
            _ => {}
        }
    }
    let min_w = (h as f64 * 0.45) as usize;
    let mut runs: Vec<(usize, usize)> = runs.into_iter().filter(|(a, b)| b - a >= min_w).collect();
    if !runs.is_empty() {
        // Split runs that hold several touching tiles.
        let mut widths: Vec<usize> = runs.iter().map(|(a, b)| b - a).collect();
        widths.sort_unstable();
        let typical = widths[0].max(h * 7 / 10);
        let mut split = Vec::new();
        for (a, b) in runs.drain(..) {
            let n = (((b - a) as f64 / typical as f64) + 0.35).floor().max(1.0) as usize;
            for k in 0..n {
                split.push((a + (b - a) * k / n, a + (b - a) * (k + 1) / n));
            }
        }
        runs = split;
    }
    if runs.is_empty() || runs.len() > slots {
        return (0..slots)
            .map(|i| (w * i / slots, w * (i + 1) / slots))
            .collect();
    }
    runs
}

/// 32x32 classifier inputs for the tiles of a straightened rack strip,
/// preprocessed like board cells.
pub fn rack_inputs(strip: &Img, slots: usize, inner_margin: f64, size: usize) -> Vec<Img> {
    rack_tile_spans(strip, slots)
        .into_iter()
        .map(|(x0, x1)| {
            let cell = strip.crop(x0, 0, x1, strip.height);
            let mh = (cell.height as f64 * inner_margin) as usize;
            let mw = (cell.width as f64 * inner_margin) as usize;
            let c = cell.crop(mw, mh, mw.max(cell.width - mw), mh.max(cell.height - mh));
            classifier_input(&prep_cell(&c), size)
        })
        .collect()
}
