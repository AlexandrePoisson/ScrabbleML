//! Automatic detection of the 15x15 grid in a photo or a camera frame.
//!
//! First the grid is looked for from its empty squares ([`crate::lattice`]),
//! which copes with slanted views, tiles and clutter; steps 2 to 5 are the
//! fallback.
//!
//! 1. Work on a reduced image (`work_side`, 800 px by default). The line
//!    response is a white top-hat (gray minus a 5x5 opening): the grid's
//!    light lines on the blue-green board.
//! 2. Board outline from its colour: the largest blue-green blob, its
//!    convex hull, the 4 longest sides of the hull intersected.
//! 3. Inside that outline (rectified to a square), a comb of 16 evenly
//!    spaced lines is fitted to the column and row profiles of the line
//!    response, counting only lines next to board-coloured squares (the
//!    white of the tiles between letter strokes responds too).
//! 4. Refinement: each corner moved by 4, 2, 1, 0.5 px to maximise the
//!    response along the 32 grid lines minus the response half a cell
//!    away; then whole-grid shifts by one cell decided by where the
//!    premium squares are.
//! 5. If the colour gives no clear grid (other board colours, dim light):
//!    Hough lines, two families of evenly spaced lines, same refinement
//!    with whole sides moved by one cell.
//! 6. Optionally refined again on a larger image (`fine_side`) for a
//!    precise result on a still photo.

use crate::cv::{self, Inter};
use crate::image::Img;
use crate::lattice;

/// A detected grid: corners in the input image's pixels (top-left,
/// top-right, bottom-right, bottom-left of the grid as seen in the image)
/// and a quality score (higher is better; below ~10 it is not a board).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridDetection {
    pub corners: [[f64; 2]; 4],
    pub score: f64,
}

/// Minimum score for [`detect_grid`] to report a board.
pub const MIN_SCORE: f64 = 12.0;

/// Score on the work image above which the grid found from the board's
/// colour is trusted without trying the Hough lines.
const GOOD_WORK_SCORE: f64 = 35.0;

#[derive(Clone)]
struct Ridge {
    w: usize,
    h: usize,
    /// Top-hat response, lightly blurred.
    r: Vec<f32>,
    /// Top-hat response.
    raw: Vec<f32>,
    /// Where the grid may lie (inside the board found by colour), if known.
    allowed: Option<Vec<bool>>,
}

/// The image reduced so that its longest side is at most `side`, and the
/// scale factor.
fn reduce(img: &Img, side: usize) -> (Img, f64) {
    let m = img.width.max(img.height);
    if m <= side {
        return (img.clone(), 1.0);
    }
    let s = side as f64 / m as f64;
    let w = ((img.width as f64 * s) as usize).max(1);
    let h = ((img.height as f64 * s) as usize).max(1);
    (cv::resize(img, w, h, Inter::Area), s)
}

/// Board-coloured pixels: the blue-green board and its navy frame
/// (blue and green clearly above red, not white).
pub(crate) fn board_mask(rgb: &Img) -> Vec<bool> {
    if rgb.channels < 3 {
        return vec![false; rgb.width * rgb.height];
    }
    rgb.data
        .chunks_exact(rgb.channels)
        .map(|p| {
            let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
            b - r > 12 && g - r > 8 && b + g < 420
        })
        .collect()
}

fn cross(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// Convex hull (Andrew's monotone chain), counter-clockwise in image
/// coordinates seen with y down... i.e. a consistent orientation.
fn convex_hull(mut pts: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let mut lower: Vec<[f64; 2]> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<[f64; 2]> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Outline of the board (outer edge of its frame) from its colour: the
/// largest board-coloured blob, its convex hull reduced to 4 vertices.
fn board_outline(rgb: &Img) -> Option<[[f64; 2]; 4]> {
    let (w, h) = (rgb.width, rgb.height);
    let mask: Vec<u8> = board_mask(rgb).iter().map(|&b| b as u8).collect();
    // Join the board squares across the white grid lines and the tiles' edges.
    let k = (w.max(h) / 32).max(3) | 1;
    let mask = morph(&mask, w, h, k, true);
    let mut label = vec![0u32; w * h];
    let mut best: (usize, u32) = (0, 0);
    let mut next = 0u32;
    let mut stack = Vec::new();
    for start in 0..w * h {
        if mask[start] == 0 || label[start] != 0 {
            continue;
        }
        next += 1;
        label[start] = next;
        stack.push(start);
        let mut area = 0usize;
        while let Some(i) = stack.pop() {
            area += 1;
            let (x, y) = (i % w, i / w);
            let mut push = |j: usize| {
                if mask[j] != 0 && label[j] == 0 {
                    label[j] = next;
                    stack.push(j);
                }
            };
            if x > 0 {
                push(i - 1);
            }
            if x + 1 < w {
                push(i + 1);
            }
            if y > 0 {
                push(i - w);
            }
            if y + 1 < h {
                push(i + w);
            }
        }
        if area > best.0 {
            best = (area, next);
        }
    }
    if best.0 < w * h / 25 {
        return None;
    }
    // Hull of the row extremes of the blob.
    let mut pts = Vec::new();
    for y in 0..h {
        let row = &label[y * w..(y + 1) * w];
        if let Some(x0) = row.iter().position(|&l| l == best.1) {
            let x1 = row.iter().rposition(|&l| l == best.1).unwrap();
            pts.push([x0 as f64, y as f64]);
            pts.push([x1 as f64 + 1.0, y as f64]);
            pts.push([x0 as f64, y as f64 + 1.0]);
            pts.push([x1 as f64 + 1.0, y as f64 + 1.0]);
        }
    }
    let mut hull = convex_hull(pts);
    if hull.len() < 4 {
        return None;
    }
    // Simplify the hull, then take its 4 longest sides and intersect
    // neighbouring ones: a corner cut off (out of the picture, glare)
    // is recovered from the two sides around it.
    while hull.len() > 8 {
        let n = hull.len();
        let i = (0..n)
            .min_by(|&a, &b| {
                let ta = cross(hull[(a + n - 1) % n], hull[a], hull[(a + 1) % n]).abs();
                let tb = cross(hull[(b + n - 1) % n], hull[b], hull[(b + 1) % n]).abs();
                ta.total_cmp(&tb)
            })
            .unwrap();
        hull.remove(i);
    }
    let n = hull.len();
    let len = |i: usize| {
        let (a, b) = (hull[i], hull[(i + 1) % n]);
        ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt()
    };
    let mut sides: Vec<usize> = (0..n).collect();
    sides.sort_by(|&a, &b| len(b).total_cmp(&len(a)));
    sides.truncate(4);
    sides.sort();
    let mut quad = [[0.0; 2]; 4];
    for k in 0..4 {
        let (i, j) = (sides[k], sides[(k + 1) % 4]);
        let (p1, p2) = (hull[i], hull[(i + 1) % n]);
        let (p3, p4) = (hull[j], hull[(j + 1) % n]);
        let (d1, d2) = (
            [p2[0] - p1[0], p2[1] - p1[1]],
            [p4[0] - p3[0], p4[1] - p3[1]],
        );
        let den = d1[0] * d2[1] - d1[1] * d2[0];
        if den.abs() < 1e-6 * len(i) * len(j) {
            return None;
        }
        let t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den;
        quad[k] = [p1[0] + t * d1[0], p1[1] + t * d1[1]];
    }
    // Sanity: a convex quad not much larger than the blob's hull.
    let qa = (cross(quad[0], quad[1], quad[2]) + cross(quad[0], quad[2], quad[3])).abs() / 2.0;
    let ha: f64 = (0..n)
        .map(|i| cross(hull[0], hull[i], hull[(i + 1) % n]))
        .sum::<f64>()
        .abs()
        / 2.0;
    let convex = (0..4).all(|i| {
        cross(quad[i], quad[(i + 1) % 4], quad[(i + 2) % 4]).signum()
            == cross(quad[0], quad[1], quad[2]).signum()
    });
    if !convex || qa > ha * 1.25 {
        return None;
    }
    let hull = quad.to_vec();
    // The dilation grew the blob by k/2.
    let q: [[f64; 2]; 4] = [hull[0], hull[1], hull[2], hull[3]];
    let c = [
        q.iter().map(|p| p[0]).sum::<f64>() / 4.0,
        q.iter().map(|p| p[1]).sum::<f64>() / 4.0,
    ];
    let r = (k / 2) as f64;
    Some(std::array::from_fn(|i| {
        let (dx, dy) = (q[i][0] - c[0], q[i][1] - c[1]);
        let d = (dx * dx + dy * dy).sqrt().max(1.0);
        [q[i][0] - dx / d * r, q[i][1] - dy / d * r]
    }))
}

fn inside_convex(q: &[[f64; 2]; 4], p: [f64; 2]) -> bool {
    let mut sign = 0.0;
    for i in 0..4 {
        let c = cross(q[i], q[(i + 1) % 4], p);
        if c != 0.0 {
            if sign != 0.0 && c.signum() != sign {
                return false;
            }
            sign = c.signum();
        }
    }
    true
}

/// Pixels inside `q` grown by `grow` around its centre.
fn allowed_mask(q: &[[f64; 2]; 4], w: usize, h: usize, grow: f64) -> Vec<bool> {
    let c = [
        q.iter().map(|p| p[0]).sum::<f64>() / 4.0,
        q.iter().map(|p| p[1]).sum::<f64>() / 4.0,
    ];
    let g: [[f64; 2]; 4] = std::array::from_fn(|i| {
        [
            c[0] + (q[i][0] - c[0]) * grow,
            c[1] + (q[i][1] - c[1]) * grow,
        ]
    });
    (0..w * h)
        .map(|i| inside_convex(&g, [(i % w) as f64 + 0.5, (i / w) as f64 + 0.5]))
        .collect()
}

/// Linear interpolation in a profile (0 outside).
fn interp(p: &[f64], x: f64) -> f64 {
    if x < 0.0 || x > (p.len() - 1) as f64 {
        return 0.0;
    }
    let i = (x as usize).min(p.len() - 2);
    let f = x - i as f64;
    p[i] * (1.0 - f) + p[i + 1] * f
}

/// Best comb of 16 evenly spaced lines in a 1-D profile: (first, step).
/// Score: response on the 16 lines minus response half a step away.
/// `margin` (in steps) is the least room left before the first line and
/// after the last one.
fn comb1d(
    p: &[f64],
    d_range: (f64, f64, f64),
    a_range: (f64, f64, f64),
    margin: (f64, f64),
) -> Option<(f64, f64)> {
    let mut best: Option<(f64, f64, f64)> = None;
    let mut d = d_range.0;
    while d <= d_range.1 {
        let mut a = a_range.0;
        while a <= a_range.1 {
            if a >= margin.0 * d && a + 15.0 * d <= (p.len() - 1) as f64 - margin.1 * d {
                let mut sc = 0.0;
                for i in 0..16 {
                    sc += interp(p, a + i as f64 * d);
                }
                for i in 0..15 {
                    sc -= 16.0 / 15.0 * interp(p, a + (i as f64 + 0.5) * d);
                }
                if best.is_none_or(|b| sc > b.0) {
                    best = Some((sc, a, d));
                }
            }
            a += a_range.2;
        }
        d += d_range.2;
    }
    best.map(|b| (b.1, b.2))
}

fn line_through(p: [f64; 2], q: [f64; 2], r: [f64; 2], s: [f64; 2]) -> Option<[f64; 2]> {
    let (d1, d2) = ([q[0] - p[0], q[1] - p[1]], [s[0] - r[0], s[1] - r[1]]);
    let den = d1[0] * d2[1] - d1[1] * d2[0];
    if den.abs() < 1e-9 {
        return None;
    }
    let t = ((r[0] - p[0]) * d2[1] - (r[1] - p[1]) * d2[0]) / den;
    Some([p[0] + t * d1[0], p[1] + t * d1[1]])
}

/// Grid inside the board outline: rectify the board to a square, then fit
/// a comb of 16 lines to the column and row profiles of the line response
/// (separately in each half, so that a slightly wrong outline still works).
fn grid_in_outline(rgb: &Img, o: &[[f64; 2]; 4]) -> Option<[[f64; 2]; 4]> {
    const R: usize = 432;
    let rf = R as f64;
    let src: [[f32; 2]; 4] = std::array::from_fn(|i| [o[i][0] as f32, o[i][1] as f32]);
    let dst = [
        [0.0, 0.0],
        [rf as f32, 0.0],
        [rf as f32, rf as f32],
        [0.0, rf as f32],
    ];
    let m = cv::get_perspective_transform(&src, &dst)?;
    let warped = cv::warp_perspective(rgb, &m, R, R)?;
    let mut rd = ridge(&cv::rgb_to_gray(&warped));
    // Only lines next to board-coloured squares: the white of the tiles
    // between letter strokes responds too, and it is not on the grid.
    let teal: Vec<u8> = board_mask(&warped).iter().map(|&b| b as u8).collect();
    let near = morph(&teal, R, R, 5, true);
    for (v, &n) in rd.r.iter_mut().zip(&near) {
        if n == 0 {
            *v = 0.0;
        }
    }
    let profile = |vertical: bool, from: usize, to: usize| -> Vec<f64> {
        (0..R)
            .map(|i| {
                (from..to)
                    .map(|j| if vertical { rd.r[j * R + i] } else { rd.r[i * R + j] } as f64)
                    .sum::<f64>()
                    / (to - from) as f64
            })
            .collect()
    };
    // The grid is 15 cells of a board about 17.3 cells wide, with a margin
    // of at least 0.7 cell on each side (the frame edge and the printed
    // row and column numbers must not be taken for grid lines), unless that
    // side of the outline is the picture's edge (board partly out of view).
    let (iw, ih) = (rgb.width as f64, rgb.height as f64);
    let on_border = |a: [f64; 2], b: [f64; 2]| {
        let near = |v: f64, lim: f64| v < 3.0 || v > lim - 3.0;
        (near(a[0], iw) && near(b[0], iw) && (a[0] - b[0]).abs() < 6.0)
            || (near(a[1], ih) && near(b[1], ih) && (a[1] - b[1]).abs() < 6.0)
    };
    let side_margin = |a: usize, b: usize| if on_border(o[a], o[b]) { 0.0 } else { 0.45 };
    let mut ends = Vec::new();
    for vertical in [true, false] {
        // Vertical lines lie between the left (3-0) and right (1-2) sides,
        // horizontal ones between the top (0-1) and bottom (2-3).
        let margin = if vertical {
            (side_margin(3, 0), side_margin(1, 2))
        } else {
            (side_margin(0, 1), side_margin(2, 3))
        };
        let full = profile(vertical, R / 8, R - R / 8);
        let (a0, d0) = comb1d(
            &full,
            (rf / 19.5, rf / 15.3, 0.1),
            (0.0, rf / 4.0, 0.25),
            margin,
        )?;
        let mut halves = Vec::new();
        for (from, to) in [(R / 16, R / 2), (R / 2, R - R / 16)] {
            let p = profile(vertical, from, to);
            let (a, d) = comb1d(
                &p,
                (d0 - 0.6, d0 + 0.6, 0.05),
                (a0 - 0.3 * d0, a0 + 0.3 * d0, 0.1),
                (0.0, 0.0),
            )?;
            let mid = (from + to) as f64 / 2.0;
            halves.push((a, a + 15.0 * d, mid));
        }
        // First and last line, each through its two half estimates.
        let (t, b) = (halves[0], halves[1]);
        let pt = |pos: f64, along: f64| if vertical { [pos, along] } else { [along, pos] };
        ends.push(((pt(t.0, t.2), pt(b.0, b.2)), (pt(t.1, t.2), pt(b.1, b.2))));
    }
    let (v0, v1) = ends[0];
    let (h0, h1) = ends[1];
    let corners = [
        line_through(v0.0, v0.1, h0.0, h0.1)?,
        line_through(v1.0, v1.1, h0.0, h0.1)?,
        line_through(v1.0, v1.1, h1.0, h1.1)?,
        line_through(v0.0, v0.1, h1.0, h1.1)?,
    ];
    let mi = cv::invert3(&m)?;
    Some(corners.map(|c| project(&mi, c[0], c[1])))
}

/// Separable min (erode) or max (dilate) filter with a k x k square,
/// borders clamped.
fn morph(src: &[u8], w: usize, h: usize, k: usize, take_max: bool) -> Vec<u8> {
    let r = (k / 2) as i64;
    let pick = |a: u8, b: u8| if take_max { a.max(b) } else { a.min(b) };
    let mut tmp = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut v = src[y * w + x];
            for d in -r..=r {
                let xx = (x as i64 + d).clamp(0, w as i64 - 1) as usize;
                v = pick(v, src[y * w + xx]);
            }
            tmp[y * w + x] = v;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut v = tmp[y * w + x];
            for d in -r..=r {
                let yy = (y as i64 + d).clamp(0, h as i64 - 1) as usize;
                v = pick(v, tmp[yy * w + x]);
            }
            out[y * w + x] = v;
        }
    }
    out
}

fn ridge(gray: &Img) -> Ridge {
    let (w, h) = (gray.width, gray.height);
    let opened = morph(&morph(&gray.data, w, h, 5, false), w, h, 5, true);
    let raw: Vec<f32> = gray
        .data
        .iter()
        .zip(&opened)
        .map(|(&g, &o)| (g as f32 - o as f32).max(0.0))
        .collect();
    // 3x3 [1 2 1] blur so that sampling half a pixel off still counts.
    let mut r = vec![0f32; w * h];
    let at = |x: i64, y: i64| {
        raw[(y.clamp(0, h as i64 - 1) as usize) * w + x.clamp(0, w as i64 - 1) as usize]
    };
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let row = |yy: i64| at(x - 1, yy) + 2.0 * at(x, yy) + at(x + 1, yy);
            r[y as usize * w + x as usize] = (row(y - 1) + 2.0 * row(y) + row(y + 1)) / 16.0;
        }
    }
    Ridge {
        w,
        h,
        r,
        raw,
        allowed: None,
    }
}

#[derive(Clone, Copy, Debug)]
struct Line {
    rho: f64,
    theta: f64,
    votes: u32,
}

/// Standard Hough transform on the strongest ridge pixels (1 px, 0.5°),
/// local maxima above `min_votes`, strongest first.
fn hough(rd: &Ridge, mask: &[bool], min_votes: u32) -> Vec<Line> {
    let (w, h) = (rd.w, rd.h);
    let n_theta = 360usize;
    let max_rho = ((w * w + h * h) as f64).sqrt().ceil() as i64;
    let n_rho = (2 * max_rho + 1) as usize;
    let (cos, sin): (Vec<f64>, Vec<f64>) = (0..n_theta)
        .map(|t| {
            let a = t as f64 * std::f64::consts::PI / n_theta as f64;
            (a.cos(), a.sin())
        })
        .unzip();
    let mut acc = vec![0u32; n_theta * n_rho];
    for y in 0..h {
        for x in 0..w {
            if !mask[y * w + x] {
                continue;
            }
            for t in 0..n_theta {
                let r = (x as f64 * cos[t] + y as f64 * sin[t]).round() as i64 + max_rho;
                acc[t * n_rho + r as usize] += 1;
            }
        }
    }
    let mut lines = Vec::new();
    for t in 0..n_theta {
        for r in 0..n_rho {
            let v = acc[t * n_rho + r];
            if v < min_votes {
                continue;
            }
            let get = |tt: i64, rr: i64| -> u32 {
                let tt = tt.rem_euclid(n_theta as i64) as usize;
                if rr < 0 || rr >= n_rho as i64 {
                    0
                } else {
                    acc[tt * n_rho + rr as usize]
                }
            };
            let (ti, ri) = (t as i64, r as i64);
            if v > get(ti - 1, ri)
                && v >= get(ti + 1, ri)
                && v > get(ti, ri - 1)
                && v >= get(ti, ri + 1)
            {
                lines.push(Line {
                    rho: (r as i64 - max_rho) as f64,
                    theta: t as f64 * std::f64::consts::PI / n_theta as f64,
                    votes: v,
                });
            }
        }
    }
    lines.sort_by_key(|l| std::cmp::Reverse(l.votes));
    lines
}

/// Best evenly spaced comb of 16 positions among `pos` (sorted):
/// returns (first, last).
fn best_comb(pos: &[f64], min_step: f64) -> Option<(f64, f64, usize)> {
    let mut best: Option<(f64, f64, f64, usize)> = None;
    for i in 0..pos.len() {
        for j in i + 1..pos.len() {
            let d = (pos[j] - pos[i]) / 15.0;
            if d < min_step {
                continue;
            }
            let (mut hits, mut err) = (0usize, 0.0);
            for n in 0..16 {
                let q = pos[i] + n as f64 * d;
                let e = pos
                    .iter()
                    .map(|p| (p - q).abs())
                    .fold(f64::INFINITY, f64::min);
                if e < 0.25 * d {
                    hits += 1;
                    err += e / d;
                }
            }
            let sc = hits as f64 - 0.5 * err;
            if best.is_none_or(|b| sc > b.0) {
                best = Some((sc, pos[i], pos[j], hits));
            }
        }
    }
    best.map(|b| (b.1, b.2, b.3))
}

fn intersect(a: &Line, b: &Line) -> Option<[f64; 2]> {
    let det = a.theta.cos() * b.theta.sin() - a.theta.sin() * b.theta.cos();
    if det.abs() < 1e-9 {
        return None;
    }
    let x = (a.rho * b.theta.sin() - b.rho * a.theta.sin()) / det;
    let y = (a.theta.cos() * b.rho - b.theta.cos() * a.rho) / det;
    Some([x, y])
}

/// First quadrilateral from the two line families.
fn initial_quad(rd: &Ridge) -> Option<[[f64; 2]; 4]> {
    let (w, h) = (rd.w, rd.h);
    let mut sorted = rd.raw.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let t = sorted[sorted.len() * 92 / 100].max(12.0);
    let mask: Vec<bool> = rd.raw.iter().map(|&v| v > t).collect();
    let lines = hough(rd, &mask, (w.min(h) as f64 * 0.25) as u32);
    if lines.len() < 8 {
        return None;
    }
    let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
    let pi = std::f64::consts::PI;
    // Two dominant orientations: vote-weighted histogram of theta (1°
    // bins, mod 180°), main peak, then the strongest peak 65°-115° away.
    let mut hist = [0f64; 180];
    for l in &lines {
        hist[(l.theta.to_degrees() as usize).min(179)] += l.votes as f64;
    }
    let smooth: Vec<f64> = (0..180i64)
        .map(|i| {
            (-2..=2i64)
                .map(|d| hist[(i + d).rem_euclid(180) as usize])
                .sum()
        })
        .collect();
    let circ = |a: f64, b: f64| {
        let d = (a - b).rem_euclid(180.0);
        d.min(180.0 - d)
    };
    let p1 = (0..180)
        .max_by(|&a, &b| smooth[a].total_cmp(&smooth[b]))
        .unwrap() as f64;
    let p2 = (0..180)
        .filter(|&i| (65.0..=115.0).contains(&circ(i as f64, p1)))
        .max_by(|&a, &b| smooth[a].total_cmp(&smooth[b]))? as f64;
    // Family 0: the more vertical orientation (normal closer to the x axis).
    let (pv, ph) = if circ(p1, 0.0) < circ(p2, 0.0) {
        (p1, p2)
    } else {
        (p2, p1)
    };
    let mut fams: [Vec<(f64, Line)>; 2] = [Vec::new(), Vec::new()];
    for l in &lines {
        let deg = l.theta.to_degrees();
        for (f, peak) in [pv, ph].into_iter().enumerate() {
            if circ(deg, peak) > 10.0 {
                continue;
            }
            // Same orientation convention for the whole family: theta
            // within 90° of the peak, flipping the sign of rho if needed.
            let mut line = *l;
            let diff = (deg - peak).rem_euclid(180.0);
            if diff > 90.0 && deg > peak {
                line = Line {
                    rho: -l.rho,
                    theta: l.theta - pi,
                    votes: l.votes,
                };
            } else if diff <= 90.0 && deg < peak {
                line = Line {
                    rho: -l.rho,
                    theta: l.theta + pi,
                    votes: l.votes,
                };
            }
            let p = line.rho - (cx * line.theta.cos() + cy * line.theta.sin());
            fams[f].push((p, line));
        }
    }
    let mut ends: Vec<(Line, Line)> = Vec::new();
    for fam in fams.iter_mut() {
        if fam.len() < 4 {
            return None;
        }
        fam.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Merge lines closer than 3 px.
        let mut pos: Vec<f64> = Vec::new();
        let mut group: Vec<f64> = Vec::new();
        for (p, _) in fam.iter() {
            if let Some(&last) = group.last() {
                if p - last > 3.0 {
                    pos.push(group.iter().sum::<f64>() / group.len() as f64);
                    group.clear();
                }
            }
            group.push(*p);
        }
        if !group.is_empty() {
            pos.push(group.iter().sum::<f64>() / group.len() as f64);
        }
        let (a, b, hits) = best_comb(&pos, w.min(h) as f64 / 60.0)?;
        if hits < 8 {
            return None;
        }
        // The strongest line within 3 px of the comb end.
        let nearest = |q: f64| {
            let d = fam
                .iter()
                .map(|x| (x.0 - q).abs())
                .fold(f64::INFINITY, f64::min);
            fam.iter()
                .filter(|x| (x.0 - q).abs() <= d + 3.0)
                .max_by_key(|x| x.1.votes)
                .unwrap()
                .1
        };
        ends.push((nearest(a), nearest(b)));
    }
    let (v0, v1) = ends[0];
    let (h0, h1) = ends[1];
    Some([
        intersect(&v0, &h0)?,
        intersect(&v1, &h0)?,
        intersect(&v1, &h1)?,
        intersect(&v0, &h1)?,
    ])
}

/// Homography from grid coordinates (0..15, 0..15) to the quad.
fn grid_homography(c: &[[f64; 2]; 4]) -> Option<[f64; 9]> {
    let src = [[0.0, 0.0], [15.0, 0.0], [15.0, 15.0], [0.0, 15.0]];
    let dst: [[f32; 2]; 4] = std::array::from_fn(|i| [c[i][0] as f32, c[i][1] as f32]);
    cv::get_perspective_transform(&src, &dst)
}

pub(crate) fn project(m: &[f64; 9], u: f64, v: f64) -> [f64; 2] {
    let z = m[6] * u + m[7] * v + m[8];
    [
        (m[0] * u + m[1] * v + m[2]) / z,
        (m[3] * u + m[4] * v + m[5]) / z,
    ]
}

const SAMPLES: usize = 121;

/// Line response along the 32 grid lines (each line: mean of its 75 %
/// strongest samples, so tiles hiding part of a line do not matter) minus
/// the mean response along the 30 half-cell lines.
fn score(rd: &Ridge, c: &[[f64; 2]; 4]) -> f64 {
    let Some(m) = grid_homography(c) else {
        return f64::NEG_INFINITY;
    };
    let sample = |u: f64, v: f64| -> f32 {
        let [x, y] = project(&m, u, v);
        if x < 0.0
            || y < 0.0
            || x >= rd.w as f64
            || y >= rd.h as f64
            || !x.is_finite()
            || !y.is_finite()
        {
            // The grid must be inside the picture...
            return -20.0;
        }
        let i = y as usize * rd.w + x as usize;
        match &rd.allowed {
            // ... and inside the board when its outline is known.
            Some(a) if !a[i] => -20.0,
            _ => rd.r[i],
        }
    };
    let mut buf = vec![0f32; SAMPLES];
    let mut line = |fixed: f64, vertical: bool, robust: bool| -> f64 {
        for (k, b) in buf.iter_mut().enumerate() {
            let t = 15.0 * k as f64 / (SAMPLES - 1) as f64;
            *b = if vertical {
                sample(fixed, t)
            } else {
                sample(t, fixed)
            };
        }
        if robust {
            buf.select_nth_unstable_by(SAMPLES / 4, |a, b| a.total_cmp(b));
            let s = &buf[SAMPLES / 4..];
            s.iter().map(|&v| v as f64).sum::<f64>() / s.len() as f64
        } else {
            buf.iter().map(|&v| v as f64).sum::<f64>() / SAMPLES as f64
        }
    };
    let mut on = 0.0;
    for i in 0..16 {
        on += line(i as f64, true, true) + line(i as f64, false, true);
    }
    let mut off = 0.0;
    for i in 0..15 {
        off += line(i as f64 + 0.5, true, false) + line(i as f64 + 0.5, false, false);
    }
    on / 32.0 - off / 30.0
}

/// Premium squares of the standard layout (the same after any rotation or
/// mirroring of the board).
pub(crate) fn is_premium(r: usize, c: usize) -> bool {
    // Fold onto the top-left quarter, then onto the triangle c <= r.
    let (r, c) = (r.min(14 - r), c.min(14 - c));
    let (r, c) = (r.max(c), r.min(c));
    matches!(
        (r, c),
        (0, 0)
            | (7, 0)
            | (1, 1)
            | (2, 2)
            | (3, 3)
            | (4, 4)
            | (7, 7)
            | (5, 1)
            | (5, 5)
            | (3, 0)
            | (6, 2)
            | (6, 6)
            | (7, 3)
    )
}

/// Fraction of the visible premium squares that look like plain board
/// squares (blue-green) under grid `c`, sampled in the colour image `rgb`.
/// Near 0 for the right grid; a grid shifted by one cell puts many premium
/// positions on plain squares. Squares under a tile are skipped.
fn plain_on_premium(rgb: &Img, c: &[[f64; 2]; 4]) -> f64 {
    let Some(m) = grid_homography(c) else {
        return 1.0;
    };
    let (mut plain, mut seen) = (0usize, 0usize);
    for r in 0..15 {
        for col in 0..15 {
            if !is_premium(r, col) {
                continue;
            }
            let mut acc = [0f64; 3];
            let mut n = 0;
            for dy in [-0.2, 0.0, 0.2] {
                for dx in [-0.2, 0.0, 0.2] {
                    let [x, y] = project(&m, col as f64 + 0.5 + dx, r as f64 + 0.5 + dy);
                    if x >= 0.0 && y >= 0.0 && (x as usize) < rgb.width && (y as usize) < rgb.height
                    {
                        for (k, a) in acc.iter_mut().enumerate() {
                            *a += rgb.at(x as usize, y as usize, k) as f64;
                        }
                        n += 1;
                    }
                }
            }
            if n == 0 {
                continue;
            }
            let [r_, g, b] = acc.map(|v| v / n as f64);
            let tile = r_.min(g).min(b) > 150.0 && r_.max(g).max(b) - r_.min(g).min(b) < 70.0;
            if tile {
                continue;
            }
            seen += 1;
            if b - r_ > 12.0 && g - r_ > 8.0 && (g - b).abs() < 18.0 {
                plain += 1;
            }
        }
    }
    if seen < 8 {
        return 1.0;
    }
    plain as f64 / seen as f64
}

/// Whole-grid shifts by one cell that the line response cannot tell apart
/// (tiles line up with the grid, the margin has lines too): pick the shift
/// that puts the premium squares where the board has them.
fn fix_shift(rd: &Ridge, rgb: &Img, mut c: [[f64; 2]; 4], mut sc: f64) -> ([[f64; 2]; 4], f64) {
    if rgb.channels < 3 {
        return (c, sc);
    }
    let mut frac = plain_on_premium(rgb, &c);
    for _ in 0..3 {
        let Some(m) = grid_homography(&c) else { break };
        let mut best: Option<([[f64; 2]; 4], f64, f64)> = None;
        for (du, dv) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            let q = [
                [du, dv],
                [15.0 + du, dv],
                [15.0 + du, 15.0 + dv],
                [du, 15.0 + dv],
            ]
            .map(|p| project(&m, p[0], p[1]));
            let (q, s) = refine_corners(rd, q, &[2.0, 1.0, 0.5]);
            let f = plain_on_premium(rgb, &q);
            if s >= 0.85 * sc && f < frac - 0.1 && best.is_none_or(|b| f < b.2) {
                best = Some((q, s, f));
            }
        }
        match best {
            Some((q, s, f)) => {
                c = q;
                sc = s;
                frac = f;
            }
            None => break,
        }
    }
    (c, sc)
}

/// Coordinate descent on the 4 corners.
fn refine_corners(rd: &Ridge, start: [[f64; 2]; 4], steps: &[f64]) -> ([[f64; 2]; 4], f64) {
    let mut c = start;
    let mut sc = score(rd, &c);
    for &step in steps {
        loop {
            let mut improved = false;
            for k in 0..4 {
                for (dx, dy) in [(step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)] {
                    let mut c2 = c;
                    c2[k][0] += dx;
                    c2[k][1] += dy;
                    let s2 = score(rd, &c2);
                    if s2 > sc {
                        c = c2;
                        sc = s2;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
    }
    (c, sc)
}

/// Structural alternatives of a quad, in grid units: the whole grid
/// shifted by one cell, or one side moved by one cell (when the quad holds
/// 14 or 16 real cells instead of 15).
fn alternatives(c: &[[f64; 2]; 4]) -> Vec<[[f64; 2]; 4]> {
    let Some(m) = grid_homography(c) else {
        return Vec::new();
    };
    let g = [[0.0, 0.0], [15.0, 0.0], [15.0, 15.0], [0.0, 15.0]];
    let mut grids: Vec<[[f64; 2]; 4]> = Vec::new();
    for (du, dv) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
        grids.push(std::array::from_fn(|k| [g[k][0] + du, g[k][1] + dv]));
    }
    // Sides: top (0,1) along -v, right (1,2) along +u, bottom (2,3) along
    // +v, left (3,0) along -u.
    for (a, b, du, dv) in [
        (0, 1, 0.0, -1.0),
        (1, 2, 1.0, 0.0),
        (2, 3, 0.0, 1.0),
        (3, 0, -1.0, 0.0),
    ] {
        for amount in [15.0 / 14.0, -15.0 / 16.0] {
            let mut q = g;
            for k in [a, b] {
                q[k][0] += du * amount;
                q[k][1] += dv * amount;
            }
            grids.push(q);
        }
    }
    grids
        .into_iter()
        .map(|q| std::array::from_fn(|k| project(&m, q[k][0], q[k][1])))
        .collect()
}

/// Corner refinement, then structural moves while one improves the score
/// by more than 2 %: every alternative is scored as is, and the 3 best are
/// refined before being compared.
fn refine(
    rd: &Ridge,
    start: [[f64; 2]; 4],
    steps: &[f64],
    structural: bool,
) -> ([[f64; 2]; 4], f64) {
    let (mut c, mut sc) = refine_corners(rd, start, steps);
    if !structural {
        return (c, sc);
    }
    let short = &steps[steps.len().saturating_sub(2)..];
    for _ in 0..6 {
        let mut alts: Vec<([[f64; 2]; 4], f64)> = alternatives(&c)
            .into_iter()
            .map(|q| (q, score(rd, &q)))
            .collect();
        alts.sort_by(|a, b| b.1.total_cmp(&a.1));
        let best = alts
            .into_iter()
            .map(|(q, _)| refine_corners(rd, q, short))
            .max_by(|a, b| a.1.total_cmp(&b.1));
        match best {
            Some((c2, s2)) if s2 > sc * 1.02 => {
                (c, sc) = refine_corners(rd, c2, steps);
            }
            _ => break,
        }
    }
    (c, sc)
}

/// The line response blurred over a (2r+1)^2 box, for a coarse search
/// with a wider basin.
fn soften(rd: &Ridge, r: usize) -> Ridge {
    let (w, h) = (rd.w, rd.h);
    let box1 = |src: &[f32], horizontal: bool| -> Vec<f32> {
        let mut out = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0;
                for d in -(r as i64)..=r as i64 {
                    let (xx, yy) = if horizontal {
                        ((x as i64 + d).clamp(0, w as i64 - 1) as usize, y)
                    } else {
                        (x, (y as i64 + d).clamp(0, h as i64 - 1) as usize)
                    };
                    acc += src[yy * w + xx];
                }
                out[y * w + x] = acc / (2 * r + 1) as f32;
            }
        }
        out
    };
    let r2 = box1(&box1(&rd.r, true), false);
    Ridge {
        w,
        h,
        r: r2,
        raw: Vec::new(),
        allowed: rd.allowed.clone(),
    }
}

/// Options of [`detect_grid`].
#[derive(Clone, Copy, Debug)]
pub struct DetectOptions {
    /// Longest side of the image used for the Hough search (800).
    pub work_side: usize,
    /// If set, refine again on an image this large (e.g. 1600) for a
    /// precise result on a still photo; `None` for live preview frames.
    pub fine_side: Option<usize>,
}

impl Default for DetectOptions {
    fn default() -> Self {
        DetectOptions {
            work_side: 800,
            fine_side: Some(1600),
        }
    }
}

/// Find the 15x15 grid. Returns `None` when no board is found or the fit
/// is too weak (score below [`MIN_SCORE`]).
pub fn detect_grid(img: &Img, opts: &DetectOptions) -> Option<GridDetection> {
    let debug = std::env::var_os("DETECT_DEBUG").is_some();
    let t0 = std::time::Instant::now();
    let lap = |what: &str| {
        if debug {
            eprintln!("  {what}: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
    };
    let (small, s) = reduce(img, opts.work_side);
    let gray = cv::rgb_to_gray(&small);
    let rd = ridge(&gray);
    lap("reduce+ridge");
    let squares = grid_from_squares(&small, &rd);
    lap("lattice");
    let (mut c, mut sc) = match squares {
        Some(found) => found,
        None => grid_from_lines(&small, &rd, debug)?,
    };
    lap("refine");
    let mut scale = s;
    if let Some(fine) = opts.fine_side {
        if fine > opts.work_side && img.width.max(img.height) > opts.work_side {
            let (big, s2) = reduce(img, fine);
            let rd2 = ridge(&cv::rgb_to_gray(&big));
            let k = s2 / s;
            let start: [[f64; 2]; 4] = std::array::from_fn(|i| [c[i][0] * k, c[i][1] * k]);
            let (c2, sc2) = refine(&rd2, start, &[2.0, 1.0, 0.5], false);
            c = c2;
            sc = sc2;
            scale = s2;
        }
    }
    lap("fine");
    if sc < MIN_SCORE {
        return None;
    }
    let corners =
        clockwise_from_top_left(std::array::from_fn(|i| [c[i][0] / scale, c[i][1] / scale]));
    Some(GridDetection { corners, score: sc })
}

/// The grid from its empty squares ([`lattice::find`]), then set on its lines.
fn grid_from_squares(small: &Img, rd: &Ridge) -> Option<([[f64; 2]; 4], f64)> {
    let q = lattice::find(small, &rd.raw)?;
    let found = refine_corners(rd, q, &[1.0, 0.5]);
    if std::env::var_os("DETECT_DEBUG").is_some() {
        eprintln!("lattice {q:.1?} -> {:.1?} score {:.2}", found.0, found.1);
    }
    (found.1 >= MIN_SCORE).then_some(found)
}

/// The grid from the outline of the board and its long lines, for the photos
/// where [`lattice::find`] sees too few empty squares.
fn grid_from_lines(small: &Img, rd: &Ridge, debug: bool) -> Option<([[f64; 2]; 4], f64)> {
    // The outline needs no precision: find it at half resolution.
    let half = cv::resize(
        small,
        (small.width / 2).max(1),
        (small.height / 2).max(1),
        Inter::Area,
    );
    let outline = board_outline(&half).map(|o| {
        o.map(|p| {
            [
                p[0] * small.width as f64 / half.width as f64,
                p[1] * small.height as f64 / half.height as f64,
            ]
        })
    });
    if debug {
        eprintln!("outline {outline:.0?}");
    }
    let mask = outline.as_ref().map(|o| allowed_mask(o, rd.w, rd.h, 1.03));
    // Blur about a tenth of a cell (cells are ~20 px on an 800 px image).
    let small_work = rd.w.max(rd.h) < 700;
    let soft = soften(rd, if small_work { 1 } else { 2 });
    // `structural`: also try moving whole sides by one cell (the Hough
    // start can be off by a line; the outline start is not).
    let try_start = |q: [[f64; 2]; 4], allowed: Option<Vec<bool>>, structural: bool| {
        // Coarse search on a blurred response (wider basin), then sharp.
        let soft = Ridge {
            allowed,
            ..soft.clone()
        };
        let (c, _) = refine(&soft, q, &[4.0, 2.0, 1.0], structural);
        let (c, sc) = refine_corners(rd, c, &[1.0, 0.5]);
        let (c, sc) = fix_shift(rd, small, c, sc);
        if debug {
            eprintln!("start {q:.1?} -> {c:.1?} score {sc:.2}");
        }
        (c, sc)
    };
    let mut best = outline
        .as_ref()
        .and_then(|o| grid_in_outline(small, o))
        .map(|q| try_start(q, mask, false));
    // Hough lines when the board's colour did not give a clear grid.
    // Thin lines respond less on a smaller image.
    let good = if small_work {
        0.75 * GOOD_WORK_SCORE
    } else {
        GOOD_WORK_SCORE
    };
    if best.is_none_or(|b| b.1 < good) {
        if let Some(r) = initial_quad(rd).map(|q| try_start(q, None, true)) {
            if best.is_none_or(|b| r.1 > b.1) {
                best = Some(r);
            }
        }
    }
    best
}

/// Corners in clockwise order on screen (y down), starting from the one
/// closest to the top-left of the image.
fn clockwise_from_top_left(q: [[f64; 2]; 4]) -> [[f64; 2]; 4] {
    let c = [
        q.iter().map(|p| p[0]).sum::<f64>() / 4.0,
        q.iter().map(|p| p[1]).sum::<f64>() / 4.0,
    ];
    let mut v = q.to_vec();
    v.sort_by(|a, b| {
        (a[1] - c[1])
            .atan2(a[0] - c[0])
            .total_cmp(&(b[1] - c[1]).atan2(b[0] - c[0]))
    });
    let first = (0..4)
        .min_by(|&i, &j| (v[i][0] + v[i][1]).total_cmp(&(v[j][0] + v[j][1])))
        .unwrap();
    std::array::from_fn(|i| v[(first + i) % 4])
}

/// Score of a given grid (corners in `img` pixels) on an image reduced to
/// `work_side`, as [`detect_grid`] computes it.
pub fn grid_score(img: &Img, corners: &[[f64; 2]; 4], work_side: usize) -> f64 {
    let (small, s) = reduce(img, work_side);
    let rd = ridge(&cv::rgb_to_gray(&small));
    score(
        &rd,
        &std::array::from_fn(|i| [corners[i][0] * s, corners[i][1] * s]),
    )
}

/// Follow a grid from one camera frame to the next: found again from its empty
/// squares, or, when too few are seen, by refining `previous` (corners in
/// `img` pixels, e.g. the last frame's result). Returns `None`
/// when the grid is lost (weak lines, or premium squares out of place), so
/// that the caller searches the whole frame again.
pub fn track_grid(img: &Img, previous: &[[f64; 2]; 4], work_side: usize) -> Option<GridDetection> {
    let (small, s) = reduce(img, work_side);
    let rd = ridge(&cv::rgb_to_gray(&small));
    // The empty squares give the grid without the previous frame, and faster.
    if let Some((c, sc)) = grid_from_squares(&small, &rd) {
        let corners = clockwise_from_top_left(c.map(|p| [p[0] / s, p[1] / s]));
        return Some(GridDetection { corners, score: sc });
    }
    let small_work = rd.w.max(rd.h) < 700;
    let soft = soften(&rd, if small_work { 1 } else { 2 });
    let mut start: [[f64; 2]; 4] =
        std::array::from_fn(|i| [previous[i][0] * s, previous[i][1] * s]);
    // The camera moved: try the previous grid shifted by up to half a cell
    // in each direction (a refinement alone would lock onto the
    // neighbouring lines once the move nears half a cell); larger moves
    // land a whole cell off, which the premium squares then settle.
    let side = |a: [f64; 2], b: [f64; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
    let cell = (0..4)
        .map(|i| side(start[i], start[(i + 1) % 4]))
        .sum::<f64>()
        / 60.0;
    // Small rotations too (about the grid's centre), up to 2 degrees.
    let centre = [
        start.iter().map(|p| p[0]).sum::<f64>() / 4.0,
        start.iter().map(|p| p[1]).sum::<f64>() / 4.0,
    ];
    let mut best = (score(&soft, &start), start);
    for deg in [-2.0f64, -1.0, 0.0, 1.0, 2.0] {
        let (sa, ca) = deg.to_radians().sin_cos();
        let turned = start.map(|p| {
            let (x, y) = (p[0] - centre[0], p[1] - centre[1]);
            [centre[0] + ca * x - sa * y, centre[1] + sa * x + ca * y]
        });
        for i in -2..=2 {
            for j in -2..=2 {
                let (dx, dy) = (i as f64 * cell / 4.0, j as f64 * cell / 4.0);
                let q = turned.map(|p| [p[0] + dx, p[1] + dy]);
                let sc = score(&soft, &q);
                if sc > best.0 {
                    best = (sc, q);
                }
            }
        }
    }
    start = best.1;
    let (c, _) = refine_corners(&soft, start, &[2.0, 1.0]);
    let (c, sc) = refine_corners(&rd, c, &[1.0, 0.5]);
    let (c, sc) = fix_shift(&rd, &small, c, sc);
    let good = if small_work {
        0.75 * GOOD_WORK_SCORE
    } else {
        GOOD_WORK_SCORE
    };
    if std::env::var_os("DETECT_DEBUG").is_some() {
        eprintln!(
            "track: score {sc:.1} (good {good:.1}), plain on premium {:.2}",
            plain_on_premium(&small, &c)
        );
    }
    // Lost: lines much weaker than a found board, or a grid off by cells.
    if sc < 0.6 * good || (small.channels >= 3 && plain_on_premium(&small, &c) > 0.3) {
        return None;
    }
    let corners = clockwise_from_top_left(std::array::from_fn(|i| [c[i][0] / s, c[i][1] / s]));
    Some(GridDetection { corners, score: sc })
}
