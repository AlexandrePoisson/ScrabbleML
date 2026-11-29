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
pub fn order_points(pts: &[[f32; 2]; 4]) -> [[f32; 2]; 4] {
    let argmin = |v: &[f32; 4]| (0..4).fold(0, |b, i| if v[i] < v[b] { i } else { b });
    let argmax = |v: &[f32; 4]| (0..4).fold(0, |b, i| if v[i] > v[b] { i } else { b });
    let s: [f32; 4] = std::array::from_fn(|i| pts[i][0] + pts[i][1]);
    let d: [f32; 4] = std::array::from_fn(|i| pts[i][1] - pts[i][0]);
    [
        pts[argmin(&s)],
        pts[argmin(&d)],
        pts[argmax(&s)],
        pts[argmax(&d)],
    ]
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
