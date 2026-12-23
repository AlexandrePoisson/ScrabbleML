//! The grid found from its empty squares.
//!
//! Seen from a player's seat, with tiles hiding the lines and other blue-green
//! things around the board (racks, bag, box), neither the outline of the board
//! nor long straight lines are reliable. The empty plain squares are: each is
//! a small blue-green parallelogram closed by the light grid lines.
//!
//! 1. Blobs of board colour between the lines; those that fill a
//!    parallelogram are squares ([`squares`]).
//! 2. From one square and two neighbours, the others are numbered step by
//!    step with a homography refitted as it grows ([`grow`]); the start that
//!    numbers the most squares wins.
//! 3. That gives the lattice, not where the 15x15 grid lies on it: the window
//!    whose premium squares fall on coloured squares is kept ([`window`]).

use crate::cv;
use crate::detect::{board_mask, is_premium, project};
use crate::image::Img;

type P2 = [f64; 2];

/// Fewest squares that make a grid.
const MIN_SQUARES: usize = 14;

struct Square {
    c: P2,
    /// Covariance of its pixels (xx, xy, yy).
    cov: [f64; 3],
    area: f64,
}

/// Blobs of board colour that fill a parallelogram. `lines` is the response
/// of the light grid lines, which separates neighbouring squares.
fn squares(rgb: &Img, lines: &[f32]) -> Vec<Square> {
    let (w, h) = (rgb.width, rgb.height);
    let mut free: Vec<bool> = board_mask(rgb)
        .iter()
        .zip(lines)
        .map(|(&m, &l)| m && l < 14.0)
        .collect();
    let largest = (w.max(h) as f64 / 10.0).powi(2);
    let mut out = Vec::new();
    let mut blob = Vec::new();
    for start in 0..w * h {
        if !free[start] {
            continue;
        }
        free[start] = false;
        blob.clear();
        blob.push(start);
        let mut next = 0;
        while next < blob.len() {
            let i = blob[next];
            next += 1;
            let (x, y) = (i % w, i / w);
            for (ok, j) in [
                (x > 0, i.wrapping_sub(1)),
                (x + 1 < w, i + 1),
                (y > 0, i.wrapping_sub(w)),
                (y + 1 < h, i + w),
            ] {
                if ok && free[j] {
                    free[j] = false;
                    blob.push(j);
                }
            }
        }
        let n = blob.len() as f64;
        if !(20.0..=largest).contains(&n) {
            continue;
        }
        let (mut sx, mut sy, mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &i in &blob {
            let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
            sx += x;
            sy += y;
            xx += x * x;
            xy += x * y;
            yy += y * y;
        }
        let c = [sx / n, sy / n];
        // 1/12: the variance of a pixel's own extent.
        let cov = [
            xx / n - c[0] * c[0] + 1.0 / 12.0,
            xy / n - c[0] * c[1],
            yy / n - c[1] * c[1] + 1.0 / 12.0,
        ];
        // A parallelogram of sides a and b has covariance (aa' + bb') / 12,
        // so its area is 12 * sqrt(det); any other shape spreads more.
        let det = (cov[0] * cov[2] - cov[1] * cov[1]).max(0.0).sqrt();
        let fill = n / (12.0 * det).max(1e-9);
        if fill > 0.86 && (cov[0] + cov[2]) / 2.0 < 2.2 * det {
            out.push(Square { c, cov, area: n });
        }
    }
    out
}

/// Least-squares homography from lattice to image points (4 or more).
fn fit(pairs: &[(P2, P2)]) -> Option<[f64; 9]> {
    if pairs.len() < 4 {
        return None;
    }
    // Normalise both sides, or the normal equations lose their precision.
    let normal = |k: usize| {
        let pt = |p: &(P2, P2)| if k == 0 { p.0 } else { p.1 };
        let n = pairs.len() as f64;
        let c = pairs
            .iter()
            .map(pt)
            .fold([0.0; 2], |a, p| [a[0] + p[0] / n, a[1] + p[1] / n]);
        let d = pairs
            .iter()
            .map(|p| (pt(p)[0] - c[0]).hypot(pt(p)[1] - c[1]))
            .sum::<f64>()
            / n;
        (c, 1.0 / d.max(1e-9))
    };
    let ((ca, ka), (cb, kb)) = (normal(0), normal(1));
    let mut a = [[0.0f64; 9]; 8];
    for (p, q) in pairs {
        let (u, v) = ((p[0] - ca[0]) * ka, (p[1] - ca[1]) * ka);
        let (x, y) = ((q[0] - cb[0]) * kb, (q[1] - cb[1]) * kb);
        for row in [
            [u, v, 1.0, 0.0, 0.0, 0.0, -u * x, -v * x, x],
            [0.0, 0.0, 0.0, u, v, 1.0, -u * y, -v * y, y],
        ] {
            for i in 0..8 {
                for j in 0..9 {
                    a[i][j] += row[i] * row[j];
                }
            }
        }
    }
    for i in 0..8 {
        let pivot = (i..8).max_by(|&r, &s| a[r][i].abs().total_cmp(&a[s][i].abs()))?;
        a.swap(i, pivot);
        if a[i][i].abs() < 1e-10 {
            return None;
        }
        let row = a[i];
        for (r, line) in a.iter_mut().enumerate() {
            if r != i {
                let k = line[i] / row[i];
                for j in i..9 {
                    line[j] -= k * row[j];
                }
            }
        }
    }
    let s: [f64; 8] = std::array::from_fn(|i| a[i][8] / a[i][i]);
    // Undo the normalisation: T_b^-1 * S * T_a.
    let s = [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], 1.0];
    let ta = [ka, 0.0, -ka * ca[0], 0.0, ka, -ka * ca[1], 0.0, 0.0, 1.0];
    let tb = [1.0 / kb, 0.0, cb[0], 0.0, 1.0 / kb, cb[1], 0.0, 0.0, 1.0];
    let mul = |a: &[f64; 9], b: &[f64; 9]| -> [f64; 9] {
        std::array::from_fn(|i| (0..3).map(|k| a[i / 3 * 3 + k] * b[k * 3 + i % 3]).sum())
    };
    Some(mul(&tb, &mul(&s, &ta)))
}

/// Steps to two neighbours of square `i` that explain its shape: with sides
/// a and b, aa' + bb' is 12 times its covariance, up to the line's width.
fn first_steps(sq: &[Square], i: usize) -> Option<(P2, P2)> {
    let s = &sq[i];
    let reach = 2.0 * s.area.sqrt();
    let near: Vec<P2> = sq
        .iter()
        .map(|o| [o.c[0] - s.c[0], o.c[1] - s.c[1]])
        .filter(|d| {
            let l = d[0].hypot(d[1]);
            l > 0.0 && l < reach
        })
        .collect();
    let want = s.cov.map(|v| 12.0 * v);
    let size = want[0] + want[2];
    let mut best: Option<(f64, P2, P2)> = None;
    for (k, a) in near.iter().enumerate() {
        for b in &near[k + 1..] {
            let got = [
                a[0] * a[0] + b[0] * b[0],
                a[0] * a[1] + b[0] * b[1],
                a[1] * a[1] + b[1] * b[1],
            ];
            let g = size / (got[0] + got[2]);
            if !(0.5..=1.05).contains(&g) {
                continue;
            }
            let e = ((got[0] * g - want[0]).abs()
                + 2.0 * (got[1] * g - want[1]).abs()
                + (got[2] * g - want[2]).abs())
                / size;
            let turn = (a[0] * b[1] - a[1] * b[0]).abs() / (a[0].hypot(a[1]) * b[0].hypot(b[1]));
            if e < 0.25 && turn > 0.3 && best.is_none_or(|x| e < x.0) {
                best = Some((e, *a, *b));
            }
        }
    }
    best.map(|b| (b.1, b.2))
}

struct Lattice {
    /// Lattice (square centres on integers) to image.
    h: [f64; 9],
    /// The numbered squares.
    at: Vec<[i32; 2]>,
}

/// Number the squares outwards from square `seed`.
fn grow(sq: &[Square], seed: usize) -> Option<Lattice> {
    let (a, b) = first_steps(sq, seed)?;
    let o = sq[seed].c;
    let mut h = [a[0], b[0], o[0], a[1], b[1], o[1], 0.0, 0.0, 1.0];
    let mut known: Vec<(usize, [i32; 2])> = vec![(seed, [0, 0])];
    for _ in 0..40 {
        let inv = cv::invert3(&h)?;
        // Numbered again at every step, next to squares already numbered.
        let mut now: Vec<(usize, [i32; 2], f64)> = Vec::new();
        for (i, s) in sq.iter().enumerate() {
            let p = project(&inv, s.c[0], s.c[1]);
            let q = [p[0].round(), p[1].round()];
            let e = (p[0] - q[0]).hypot(p[1] - q[1]);
            let near = known.iter().any(|(_, k)| {
                (k[0] as f64 - q[0]).abs() <= 2.0 && (k[1] as f64 - q[1]).abs() <= 2.0
            });
            if e > 0.2 || !near {
                continue;
            }
            let q = [q[0] as i32, q[1] as i32];
            match now.iter_mut().find(|n| n.1 == q) {
                Some(n) if n.2 <= e => {}
                Some(n) => *n = (i, q, e),
                None => now.push((i, q, e)),
            }
        }
        let pairs: Vec<(P2, P2)> = now
            .iter()
            .map(|n| ([n.1[0] as f64, n.1[1] as f64], sq[n.0].c))
            .collect();
        let next: Vec<(usize, [i32; 2])> = now.iter().map(|n| (n.0, n.1)).collect();
        let done = next == known;
        // Too few squares for a perspective: keep the two first steps.
        if pairs.len() >= 8 {
            h = fit(&pairs)?;
        }
        known = next;
        if done || known.is_empty() {
            break;
        }
    }
    Some(Lattice {
        h,
        at: known.into_iter().map(|k| k.1).collect(),
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Look {
    Plain,
    Coloured,
    /// A tile, a hand, or out of the picture.
    Hidden,
}

fn look(rgb: &Img, h: &[f64; 9], u: f64, v: f64) -> Look {
    let mut acc = [0.0f64; 3];
    for dy in [-0.2, 0.0, 0.2] {
        for dx in [-0.2, 0.0, 0.2] {
            let [x, y] = project(h, u + dx, v + dy);
            if !(x >= 0.0 && y >= 0.0 && x < rgb.width as f64 && y < rgb.height as f64) {
                return Look::Hidden;
            }
            for (k, a) in acc.iter_mut().enumerate() {
                *a += rgb.at(x as usize, y as usize, k) as f64 / 9.0;
            }
        }
    }
    let [r, g, b] = acc;
    let (max, min) = (r.max(g).max(b), r.min(g).min(b));
    if min > 0.6 * max && max > 90.0 {
        Look::Hidden
    } else if b - r > 12.0 && g - r > 8.0 && (g - b).abs() < 0.35 * b {
        Look::Plain
    } else {
        Look::Coloured
    }
}

/// First column and row of the 15x15 grid on the lattice.
fn window(rgb: &Img, l: &Lattice) -> Option<[i32; 2]> {
    let range = |k: usize| {
        let v = l.at.iter().map(|p| p[k]);
        (v.clone().min().unwrap_or(0), v.max().unwrap_or(0))
    };
    let ((x0, x1), (y0, y1)) = (range(0), range(1));
    let mut scores = Vec::new();
    for oy in (y1 - 16)..=(y0 + 2) {
        for ox in (x1 - 16)..=(x0 + 2) {
            let mut score = 0.0f64;
            for p in &l.at {
                let (c, r) = (p[0] - ox, p[1] - oy);
                let inside = (0..15).contains(&c) && (0..15).contains(&r);
                score += if inside && !is_premium(r as usize, c as usize) {
                    1.0
                } else {
                    -2.0
                };
            }
            for r in 0..15 {
                for c in 0..15 {
                    let seen = look(rgb, &l.h, (ox + c) as f64, (oy + r) as f64);
                    score += match (is_premium(r as usize, c as usize), seen) {
                        (_, Look::Hidden) => 0.0,
                        (true, Look::Coloured) => 1.0,
                        (true, Look::Plain) => -2.0,
                        (false, Look::Coloured) => -1.0,
                        (false, Look::Plain) => 0.0,
                    };
                }
            }
            scores.push((score, [ox, oy]));
        }
    }
    scores.sort_by(|a, b| b.0.total_cmp(&a.0));
    let best = scores.first()?;
    // Another window nearly as good: the premium squares do not settle it.
    let clear = scores.get(1).is_none_or(|s| best.0 - s.0 >= 4.0);
    if std::env::var_os("DETECT_DEBUG").is_some() {
        eprintln!(
            "lattice: {} squares, windows {:?}",
            l.at.len(),
            &scores[..scores.len().min(3)]
        );
    }
    (clear && best.0 > 0.4 * l.at.len() as f64).then_some(best.1)
}

/// Corners of the 15x15 grid in `rgb` pixels, `lines` being the response of
/// the light grid lines on the same image.
pub(crate) fn find(rgb: &Img, lines: &[f32]) -> Option<[P2; 4]> {
    if rgb.channels < 3 {
        return None;
    }
    let sq = squares(rgb, lines);
    if sq.len() < MIN_SQUARES {
        return None;
    }
    let mut best: Option<Lattice> = None;
    // Starts spread over the picture; one good start is enough.
    let step = (sq.len() / 40).max(1);
    for seed in (0..sq.len()).step_by(step) {
        if let Some(l) = grow(&sq, seed) {
            if best.as_ref().is_none_or(|b| l.at.len() > b.at.len()) {
                best = Some(l);
            }
        }
    }
    let l = best.filter(|l| l.at.len() >= MIN_SQUARES)?;
    let [ox, oy] = window(rgb, &l)?;
    let (x, y) = (ox as f64 - 0.5, oy as f64 - 0.5);
    let q = [[x, y], [x + 15.0, y], [x + 15.0, y + 15.0], [x, y + 15.0]]
        .map(|p| project(&l.h, p[0], p[1]));
    q.iter().flatten().all(|v| v.is_finite()).then_some(q)
}
