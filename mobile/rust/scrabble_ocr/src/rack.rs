//! Finding the player's rack in a photo or a camera frame, and its tiles.
//!
//! Tiles are light and nearly grey, the rack is dark: the light areas of the
//! image are candidates, alone or in a row (tiles that touch make a single
//! area, gaps on the rack make several). For each row, [`find_rows`] fits the
//! quadrilateral around the tiles, and [`Row::cuts`] proposes the ways to cut
//! it into tiles of equal width. The network then tells which row and which
//! cut read best ([`crate::BoardOcr::find_rack`]): paper, sleeves or half
//! tiles do not look like letters.

use crate::cv::{self, Inter};
use crate::image::Img;
use crate::pipeline;
use crate::Cell;

/// Tiles a rack holds.
pub const RACK_SIZE: usize = 7;

/// Longest side of the reduced image in which rows are searched.
const WORK_SIDE: usize = 640;

/// Largest height of a straightened row.
const STRIP_HEIGHT: f64 = 128.0;

/// Levels above which a pixel may be a tile, for dim and bright scenes.
const LEVELS: [u8; 6] = [60, 85, 115, 145, 175, 205];

/// Width of a tile over the height of the row. Tiles are nearly square, less
/// so when the rack is seen from the side or from above.
const MIN_ASPECT: f64 = 0.6;
const MAX_ASPECT: f64 = 1.35;

type Pt = [f64; 2];

/// The rack as read.
#[derive(Clone, Debug)]
pub struct RackReading {
    /// Tiles from left to right, `'?'` for a blank.
    pub tiles: Vec<Cell>,
    /// Around the tiles, in photo pixels: top-left, top-right, bottom-right
    /// and bottom-left as the letters are read.
    pub corners: [Pt; 4],
}

impl RackReading {
    pub fn letters(&self) -> String {
        self.tiles.iter().map(|c| c.label).collect()
    }
}

/// A row of light areas that may be the tiles of a rack.
#[derive(Clone, Debug)]
pub struct Row {
    /// Around the tiles, in photo pixels: first, last tile along the top,
    /// then back along the bottom, for letters whose right is `right`.
    pub corners: [Pt; 4],
    /// Extents of the light areas along the row, 0 to 1 in the strip.
    pub spans: Vec<(f64, f64)>,
    /// Width of the straightened strip over its height.
    pub aspect: f64,
    /// Height of the row in photo pixels.
    pub height: f64,
    /// How far the letters' right is from the viewer's: 1 for a level rack,
    /// 0 for a rack seen upright (phone held sideways).
    pub level: f64,
}

impl Row {
    /// The highest [`evidence`] a cut of this row can have.
    pub fn best_score(&self) -> f64 {
        let n = ((self.aspect / MIN_ASPECT).ceil() as usize).clamp(1, RACK_SIZE);
        evidence(n, 0, self.height)
    }

    /// Ways to cut the row into at most [`RACK_SIZE`] tiles of about the same
    /// width: for each, the extents of its tiles in the strip, 0 to 1.
    pub fn cuts(&self) -> Vec<Vec<(f64, f64)>> {
        let mut counts: Vec<Vec<usize>> = Vec::new();
        let mut a = MIN_ASPECT;
        while a <= MAX_ASPECT {
            let n: Vec<usize> = self
                .spans
                .iter()
                .map(|s| ((s.1 - s.0) * self.aspect / a).round() as usize)
                .collect();
            let fits = self.spans.iter().zip(&n).all(|(s, &n)| {
                let w = (s.1 - s.0) * self.aspect / n.max(1) as f64;
                n > 0 && (0.87..1.15).contains(&(w / a))
            });
            if fits && n.iter().sum::<usize>() <= RACK_SIZE && !counts.contains(&n) {
                counts.push(n);
            }
            a += 0.05;
        }
        counts
            .iter()
            .map(|n| {
                let mut tiles = Vec::new();
                for (&(x0, x1), &n) in self.spans.iter().zip(n) {
                    let w = (x1 - x0) / n as f64;
                    tiles.extend((0..n).map(|k| (x0 + w * k as f64, x0 + w * (k + 1) as f64)));
                }
                tiles
            })
            .collect()
    }

    /// The row straightened, at the resolution of the photo.
    pub fn strip(&self, photo: &Img) -> Option<Img> {
        let h = self.height.round().max(8.0);
        let w = (h * self.aspect).round().max(8.0);
        let c = self.corners.map(|p| [p[0] as f32, p[1] as f32]);
        let (wf, hf) = ((w - 1.0) as f32, (h - 1.0) as f32);
        let m = cv::get_perspective_transform(&c, &[[0.0, 0.0], [wf, 0.0], [wf, hf], [0.0, hf]])?;
        let strip = brighten(cv::warp_perspective(photo, &m, w as usize, h as usize)?);
        // More detail than the network was trained on only costs time.
        let k = STRIP_HEIGHT / h;
        if k >= 1.0 {
            return Some(strip);
        }
        Some(cv::resize(
            &strip,
            (w * k) as usize,
            STRIP_HEIGHT as usize,
            Inter::Area,
        ))
    }

    /// The row with its letters the other way up.
    pub fn turned(&self) -> Row {
        let [a, b, c, d] = self.corners;
        Row {
            corners: [c, d, a, b],
            spans: self
                .spans
                .iter()
                .rev()
                .map(|s| (1.0 - s.1, 1.0 - s.0))
                .collect(),
            ..self.clone()
        }
    }
}

/// The network learnt from well-lit tiles: in a dim room, bring the tiles'
/// grey (most of the strip) back to a usual one.
fn brighten(mut strip: Img) -> Img {
    const USUAL: f64 = 200.0;
    let mut v = cv::rgb_to_gray(&strip).data;
    let k = v.len() * 6 / 10;
    let tile = *v.select_nth_unstable(k).1 as f64;
    if tile > 0.0 && tile < USUAL {
        for x in strip.data.iter_mut() {
            *x = (*x as f64 * USUAL / tile).round().min(255.0) as u8;
        }
    }
    strip
}

/// How much a row of sure letters looks like the rack: it has more tiles
/// than chance alignments, and larger ones than the board's, since the camera
/// aims at it. A blank, which plain things look like, counts less.
pub fn evidence(letters: usize, blanks: usize, height: f64) -> f64 {
    1.5 * letters as f64 + 0.5 * blanks as f64 + 2.0 * height.ln()
}

/// The tile between `x0` and `x1` (0 to 1) of a strip: its middle, as the
/// board's squares are cut.
pub fn tile_crop(strip: &Img, (x0, x1): (f64, f64), inner_margin: f64) -> Img {
    let w = strip.width as f64;
    let m = (x1 - x0) * inner_margin;
    let my = (strip.height as f64 * inner_margin) as usize;
    strip.crop(
        ((x0 + m) * w).round() as usize,
        my,
        ((x1 - m) * w).round() as usize,
        strip.height - my,
    )
}

/// 32x32 classifier input of a tile crop.
pub fn tile_input(crop: &Img, size: usize) -> Img {
    pipeline::classifier_input(&pipeline::prep_cell(crop), size)
}

/// Whether a tile crop bears no letter: nothing on it is much darker than
/// the tile itself.
pub fn is_blank(crop: &Img) -> bool {
    let mut v = cv::rgb_to_gray(crop).data;
    v.sort_unstable();
    let at = |q: f64| v[((v.len() - 1) as f64 * q) as usize] as f64;
    !v.is_empty() && at(0.03) > 0.7 * at(0.6)
}

/// A connected light area of the reduced image.
struct Area {
    centre: Pt,
    /// Outline: first and last pixel of each of its rows and columns.
    outline: Vec<Pt>,
}

/// Rows of light areas in `photo`, the highest [`Row::best_score`] first. `right` is the
/// direction of the viewer's right in the photo ([1, 0] when it is upright).
pub fn find_rows(photo: &Img, right: Pt) -> Vec<Row> {
    let longest = photo.width.max(photo.height);
    let s = (WORK_SIDE as f64 / longest as f64).min(1.0);
    let small = cv::resize(
        photo,
        ((photo.width as f64 * s) as usize).max(1),
        ((photo.height as f64 * s) as usize).max(1),
        Inter::Area,
    );
    let mut rows: Vec<Row> = Vec::new();
    for level in LEVELS {
        let areas = light_areas(&small, level);
        for seed in 0..areas.len() {
            for axis in axes(&areas[seed]) {
                let Some(row) = grow(&areas, seed, axis, right, 1.0 / s) else {
                    continue;
                };
                if !rows.iter().any(|r| same(r, &row)) {
                    rows.push(row);
                }
            }
        }
    }
    rows.sort_by(|a, b| b.best_score().total_cmp(&a.best_score()));
    rows
}

/// Whether two rows are the same one found twice.
fn same(a: &Row, b: &Row) -> bool {
    a.spans.len() == b.spans.len()
        && a.corners
            .iter()
            .zip(&b.corners)
            .all(|(p, q)| (p[0] - q[0]).hypot(p[1] - q[1]) < 0.04 * a.height)
}

fn light_areas(img: &Img, level: u8) -> Vec<Area> {
    let (w, h) = (img.width, img.height);
    let mut light: Vec<bool> = img
        .data
        .chunks_exact(3)
        .map(|p| {
            let max = p[0].max(p[1]).max(p[2]) as u32;
            let min = p[0].min(p[1]).min(p[2]) as u32;
            // Warm light turns tiles yellow, never blue or green.
            let grey = if p[0] as u32 == max { 60 } else { 30 };
            max > level as u32 && (max - min) * 100 < grey * max
        })
        .collect();
    let min_side = w.max(h) as f64 / 40.0;
    let mut areas = Vec::new();
    let mut stack = Vec::new();
    for start in 0..w * h {
        if !light[start] {
            continue;
        }
        light[start] = false;
        stack.push(start);
        let mut pixels = Vec::new();
        let mut cut_off = false;
        while let Some(i) = stack.pop() {
            pixels.push(i);
            let (x, y) = (i % w, i / w);
            cut_off |= x == 0 || y == 0 || x + 1 == w || y + 1 == h;
            for (ok, j) in [
                (x > 0, i.wrapping_sub(1)),
                (x + 1 < w, i + 1),
                (y > 0, i.wrapping_sub(w)),
                (y + 1 < h, i + w),
            ] {
                if ok && light[j] {
                    light[j] = false;
                    stack.push(j);
                }
            }
        }
        // The rack is wholly in the picture; tables, sleeves, sheets of paper
        // often are not.
        if cut_off || (pixels.len() as f64) < 0.5 * min_side * min_side {
            continue;
        }
        let mut by_row = std::collections::BTreeMap::new();
        let mut by_col = std::collections::BTreeMap::new();
        for &i in &pixels {
            let (x, y) = (i % w, i / w);
            let r = by_row.entry(y).or_insert((x, x));
            *r = (r.0.min(x), r.1.max(x));
            let c = by_col.entry(x).or_insert((y, y));
            *c = (c.0.min(y), c.1.max(y));
        }
        let mut outline: Vec<Pt> = Vec::new();
        for (&y, &(a, b)) in &by_row {
            outline.push([a as f64, y as f64 + 0.5]);
            outline.push([b as f64 + 1.0, y as f64 + 0.5]);
        }
        for (&x, &(a, b)) in &by_col {
            outline.push([x as f64 + 0.5, a as f64]);
            outline.push([x as f64 + 0.5, b as f64 + 1.0]);
        }
        let (x0, x1) = extent(&outline, [1.0, 0.0]);
        let (y0, y1) = extent(&outline, [0.0, 1.0]);
        areas.push(Area {
            centre: [(x0 + x1) / 2.0, (y0 + y1) / 2.0],
            outline,
        });
    }
    areas
}

fn dot(a: Pt, b: Pt) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// A quarter turn clockwise as seen (y goes down): from right to down.
fn down(a: Pt) -> Pt {
    [-a[1], a[0]]
}

fn extent(pts: &[Pt], axis: Pt) -> (f64, f64) {
    pts.iter()
        .map(|&p| dot(p, axis))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
            (a.min(v), b.max(v))
        })
}

/// Directions of the sides of the smallest rectangle around an area, the
/// long side first; the short one only when the area could be a single tile.
fn axes(a: &Area) -> Vec<Pt> {
    let best = (0..45)
        .map(|k| {
            let t = (k as f64 * 2.0).to_radians();
            let u = [t.cos(), t.sin()];
            let (a0, a1) = extent(&a.outline, u);
            let (b0, b1) = extent(&a.outline, down(u));
            (a1 - a0, b1 - b0, u)
        })
        .min_by(|p, q| (p.0 * p.1).total_cmp(&(q.0 * q.1)));
    let Some((w, h, u)) = best else {
        return Vec::new();
    };
    let (long, short) = if w >= h { (u, down(u)) } else { (down(u), u) };
    if w.max(h) < 1.7 * w.min(h) {
        vec![long, short]
    } else {
        vec![long]
    }
}

/// The areas in line with `seed` along `axis`, as a [`Row`].
fn grow(areas: &[Area], seed: usize, axis: Pt, right: Pt, scale: f64) -> Option<Row> {
    let mut u = if dot(axis, right) < 0.0 {
        [-axis[0], -axis[1]]
    } else {
        axis
    };
    let mut members = vec![seed];
    // The first pass looks along the seed's own side, the second along the
    // edges of the row it found.
    for _ in 0..2 {
        let v = down(u);
        let (b0, b1) = extent(&areas[seed].outline, v);
        let h = b1 - b0;
        let mut line: Vec<(usize, f64, f64)> = Vec::new();
        for (i, a) in areas.iter().enumerate() {
            let (c0, c1) = extent(&a.outline, v);
            let off = dot(a.centre, v) - dot(areas[seed].centre, v);
            let along = (dot(a.centre, u) - dot(areas[seed].centre, u)).abs();
            // Room for the axis' error and for the perspective.
            if i == seed
                || ((0.65..1.5).contains(&((c1 - c0) / h)) && off.abs() < 0.2 * h + 0.06 * along)
            {
                let (a0, a1) = extent(&a.outline, u);
                line.push((i, a0, a1));
            }
        }
        line.sort_by(|a, b| a.1.total_cmp(&b.1));
        // Areas next to the seed, without a gap longer than the rack allows.
        let at = line.iter().position(|a| a.0 == seed)?;
        let near = |a: &(usize, f64, f64), b: &(usize, f64, f64)| b.1 - a.2 < 5.0 * h;
        let mut first = at;
        while first > 0 && near(&line[first - 1], &line[first]) {
            first -= 1;
        }
        let mut last = at;
        while last + 1 < line.len() && near(&line[last], &line[last + 1]) {
            last += 1;
        }
        members = line[first..=last].iter().map(|a| a.0).collect();
        let pts: Vec<Pt> = members
            .iter()
            .flat_map(|&i| areas[i].outline.iter().copied())
            .collect();
        let ((ta, _), (ba, _)) = edges(&pts, u)?;
        // Along the middle of both edges.
        let slope = (ta + ba) / 2.0;
        let n = (1.0 + slope * slope).sqrt();
        u = [(u[0] + slope * v[0]) / n, (u[1] + slope * v[1]) / n];
    }
    let v = down(u);
    let pts: Vec<Pt> = members
        .iter()
        .flat_map(|&i| areas[i].outline.iter().copied())
        .collect();
    let ((ta, tb), (ba, bb)) = edges(&pts, u)?;
    let (x0, x1) = extent(&pts, u);
    let height = |x: f64| (ba - ta) * x + bb - tb;
    let (h0, h1) = (height(x0), height(x1));
    if h0 <= 0.0 || h1 <= 0.0 || !(0.6..1.7).contains(&(h1 / h0)) {
        return None;
    }
    // The areas must fill the row between its edges, or it is not a row of
    // rectangles.
    let h = (h0 + h1) / 2.0;
    for &i in &members {
        let (a0, a1) = extent(&areas[i].outline, u);
        let (b0, b1) = extent(&areas[i].outline, v);
        let mid = (a0 + a1) / 2.0;
        if (b1 - b0) > 1.35 * height(mid) + ((ta + ba) / 2.0 * (a1 - a0)).abs()
            || a1 - a0 < 0.45 * h
        {
            return None;
        }
    }
    let point = |x: f64, y: f64| [(x * u[0] + y * v[0]) * scale, (x * u[1] + y * v[1]) * scale];
    let corners = [
        point(x0, ta * x0 + tb),
        point(x1, ta * x1 + tb),
        point(x1, ba * x1 + bb),
        point(x0, ba * x0 + bb),
    ];
    // The higher end is nearer: where the point at x stands in the straightened strip.
    let to_strip = |x: f64| {
        let t = (x - x0) / (x1 - x0);
        t * h1 / (t * h1 + (1.0 - t) * h0)
    };
    let mut spans: Vec<(f64, f64)> = members
        .iter()
        .map(|&i| {
            let (a0, a1) = extent(&areas[i].outline, u);
            (to_strip(a0), to_strip(a1))
        })
        .collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    Some(Row {
        corners,
        spans,
        aspect: (x1 - x0) / h,
        height: h * scale,
        level: dot(u, right).abs(),
    })
}

type Line = (f64, f64);

/// The top and bottom edges of a row along `u`: `down = a * along + b`. The
/// outline's extreme points are taken by bins, and a line is fitted that
/// ignores rounded corners and notches between tiles.
fn edges(pts: &[Pt], u: Pt) -> Option<(Line, Line)> {
    let v = down(u);
    let (x0, x1) = extent(pts, u);
    let n = ((x1 - x0) / 2.0) as usize;
    if n < 5 {
        return None;
    }
    let mut bins = vec![(f64::INFINITY, f64::NEG_INFINITY); n];
    for &p in pts {
        let k = (((dot(p, u) - x0) / (x1 - x0) * n as f64) as usize).min(n - 1);
        let y = dot(p, v);
        bins[k] = (bins[k].0.min(y), bins[k].1.max(y));
    }
    let x = |k: usize| x0 + (k as f64 + 0.5) * (x1 - x0) / n as f64;
    let filled = || bins.iter().enumerate().filter(|b| b.1 .0.is_finite());
    let top: Vec<Pt> = filled().map(|(k, b)| [x(k), b.0]).collect();
    let bottom: Vec<Pt> = filled().map(|(k, b)| [x(k), b.1]).collect();
    Some((fit(&top)?, fit(&bottom)?))
}

/// Line through most of the points: least squares, then again without the
/// points further than twice the median distance.
fn fit(pts: &[Pt]) -> Option<Line> {
    let mut kept = pts.to_vec();
    let mut line = (0.0, 0.0);
    for _ in 0..4 {
        let n = kept.len() as f64;
        if n < 3.0 {
            return None;
        }
        let mx = kept.iter().map(|p| p[0]).sum::<f64>() / n;
        let my = kept.iter().map(|p| p[1]).sum::<f64>() / n;
        let sxx: f64 = kept.iter().map(|p| (p[0] - mx).powi(2)).sum();
        let sxy: f64 = kept.iter().map(|p| (p[0] - mx) * (p[1] - my)).sum();
        if sxx <= 0.0 {
            return None;
        }
        let a = sxy / sxx;
        line = (a, my - a * mx);
        let away = |p: &Pt| (p[1] - line.0 * p[0] - line.1).abs();
        let mut d: Vec<f64> = pts.iter().map(away).collect();
        d.sort_by(f64::total_cmp);
        let limit = (2.0 * d[d.len() / 2]).max(0.75);
        kept = pts.iter().copied().filter(|p| away(p) <= limit).collect();
    }
    Some(line)
}
