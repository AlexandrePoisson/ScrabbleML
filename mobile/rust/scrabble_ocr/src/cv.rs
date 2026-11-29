#![allow(clippy::needless_range_loop)] // index loops mirror the C++ code they reproduce
//! Bit-exact re-implementations of the few OpenCV routines that
//! `src/scrabble/ocr.py` uses on 8-bit images.
//!
//! Each function follows the OpenCV 4.x/5.x C++ code path that the
//! `opencv-python` wheels take on x86-64 (fixed-point where OpenCV uses fixed
//! point, `f32`/`f64` where it uses floats, same rounding), so that the
//! phone computes the same pixels as the Python web app. The tests in
//! `tests/` compare against values produced by OpenCV itself.
//!
//! Rust never fuses `a * b + c` into an FMA, so the results are the same on
//! x86-64 and on aarch64.

use crate::image::Img;

/// `saturate_cast<uchar>(float)`: round half to even, then clamp.
#[inline]
fn sat_u8_f32(v: f32) -> u8 {
    let r = v.round_ties_even();
    if r <= 0.0 {
        0
    } else if r >= 255.0 {
        255
    } else {
        r as u8
    }
}

#[inline]
fn sat_u8_i32(v: i64) -> u8 {
    v.clamp(0, 255) as u8
}

/// `saturate_cast<short>(float)`.
#[inline]
fn sat_i16_f32(v: f32) -> i16 {
    let r = v.round_ties_even();
    r.clamp(i16::MIN as f32, i16::MAX as f32) as i16
}

/// `cvFloor` on a float (the C++ code casts the double to float first).
#[inline]
fn floor_i(v: f64) -> i64 {
    v.floor() as i64
}

// ---------------------------------------------------------------------------
// Color
// ---------------------------------------------------------------------------

/// `cv2.cvtColor(bgr, COLOR_BGR2GRAY)` for an image stored as **RGB**.
/// OpenCV uses 15-bit fixed-point coefficients.
pub fn rgb_to_gray(src: &Img) -> Img {
    if src.channels == 1 {
        return src.clone();
    }
    assert!(src.channels == 3);
    let mut out = Vec::with_capacity(src.width * src.height);
    for px in src.data.chunks_exact(3) {
        let (r, g, b) = (px[0] as u32, px[1] as u32, px[2] as u32);
        out.push(((b * 3735 + g * 19235 + r * 9798 + (1 << 14)) >> 15) as u8);
    }
    Img::from_raw(src.width, src.height, 1, out)
}

// ---------------------------------------------------------------------------
// Resize
// ---------------------------------------------------------------------------

/// Interpolation modes of `cv2.resize` used by ocr.py / the web app.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inter {
    Linear,
    Cubic,
    Area,
}

/// `cv2.resize(src, (dw, dh), interpolation=mode)` for 8-bit images.
pub fn resize(src: &Img, dw: usize, dh: usize, mode: Inter) -> Img {
    assert!(dw > 0 && dh > 0 && src.width > 0 && src.height > 0);
    if dw == src.width && dh == src.height {
        return src.clone();
    }
    let inv_scale_x = dw as f64 / src.width as f64;
    let inv_scale_y = dh as f64 / src.height as f64;
    let scale_x = 1.0 / inv_scale_x;
    let scale_y = 1.0 / inv_scale_y;
    if mode == Inter::Area && scale_x >= 1.0 && scale_y >= 1.0 {
        let ix = scale_x.round_ties_even();
        let iy = scale_y.round_ties_even();
        if (scale_x - ix).abs() < f64::EPSILON && (scale_y - iy).abs() < f64::EPSILON {
            return resize_area_fast(src, dw, dh, ix as usize, iy as usize);
        }
        return resize_area(src, dw, dh, scale_x, scale_y);
    }
    resize_generic(
        src,
        dw,
        dh,
        mode,
        scale_x,
        scale_y,
        inv_scale_x,
        inv_scale_y,
    )
}

/// INTER_AREA with integer factors (`ResizeAreaFast_Invoker`).
fn resize_area_fast(src: &Img, dw: usize, dh: usize, sx: usize, sy: usize) -> Img {
    let cn = src.channels;
    let mut dst = Img::new(dw, dh, cn);
    let area = (sx * sy) as i64;
    let scale = 1.0f32 / area as f32;
    let sw = src.width;
    for dy in 0..dh {
        for dx in 0..dw {
            for c in 0..cn {
                let mut sum: i64 = 0;
                let mut inside = true;
                for yy in 0..sy {
                    for xx in 0..sx {
                        let x = dx * sx + xx;
                        let y = dy * sy + yy;
                        if x >= sw || y >= src.height {
                            inside = false;
                            continue;
                        }
                        sum += src.at(x, y, c) as i64;
                    }
                }
                let v = if area == 4 && inside {
                    ((sum + 2) >> 2) as u8
                } else {
                    sat_u8_f32(sum as f32 * scale)
                };
                dst.data[(dy * dw + dx) * cn + c] = v;
            }
        }
    }
    dst
}

struct AreaTab {
    di: usize,
    si: usize,
    alpha: f32,
}

/// `computeResizeAreaTab` (without the channel multiplication).
fn area_tab(ssize: usize, dsize: usize, scale: f64) -> Vec<AreaTab> {
    let mut tab = Vec::with_capacity(ssize * 2);
    for dx in 0..dsize {
        let fsx1 = dx as f64 * scale;
        let fsx2 = fsx1 + scale;
        let cell_width = scale.min(ssize as f64 - fsx1);
        let mut sx1 = fsx1.ceil() as i64;
        let mut sx2 = fsx2.floor() as i64;
        sx2 = sx2.min(ssize as i64 - 1);
        sx1 = sx1.min(sx2);
        if sx1 as f64 - fsx1 > 1e-3 {
            tab.push(AreaTab {
                di: dx,
                si: (sx1 - 1) as usize,
                alpha: ((sx1 as f64 - fsx1) / cell_width) as f32,
            });
        }
        for sx in sx1..sx2 {
            tab.push(AreaTab {
                di: dx,
                si: sx as usize,
                alpha: (1.0 / cell_width) as f32,
            });
        }
        if fsx2 - sx2 as f64 > 1e-3 {
            let a = (fsx2 - sx2 as f64).min(1.0).min(cell_width) / cell_width;
            tab.push(AreaTab {
                di: dx,
                si: sx2 as usize,
                alpha: a as f32,
            });
        }
    }
    tab
}

/// INTER_AREA decimation with non-integer factors (`ResizeArea_Invoker`).
fn resize_area(src: &Img, dw: usize, dh: usize, scale_x: f64, scale_y: f64) -> Img {
    let cn = src.channels;
    let xtab = area_tab(src.width, dw, scale_x);
    let ytab = area_tab(src.height, dh, scale_y);
    let width = dw * cn;
    let mut dst = Img::new(dw, dh, cn);
    let mut buf = vec![0f32; width];
    let mut sum = vec![0f32; width];
    let mut prev_dy = ytab[0].di;
    for yt in &ytab {
        let beta = yt.alpha;
        let dy = yt.di;
        let s = src.row(yt.si);
        buf.iter_mut().for_each(|v| *v = 0.0);
        for xt in &xtab {
            let dxn = xt.di * cn;
            let sxn = xt.si * cn;
            for c in 0..cn {
                buf[dxn + c] += s[sxn + c] as f32 * xt.alpha;
            }
        }
        if dy != prev_dy {
            let d = &mut dst.data[prev_dy * width..(prev_dy + 1) * width];
            for x in 0..width {
                d[x] = sat_u8_f32(sum[x]);
                sum[x] = beta * buf[x];
            }
            prev_dy = dy;
        } else {
            for x in 0..width {
                sum[x] += beta * buf[x];
            }
        }
    }
    let d = &mut dst.data[prev_dy * width..(prev_dy + 1) * width];
    for x in 0..width {
        d[x] = sat_u8_f32(sum[x]);
    }
    dst
}

/// OpenCV's `interpolateCubic` (A = -0.75), in f32.
fn cubic_coeffs(x: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let c0 = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
    let c1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let c2 = ((A + 2.0) * (1.0 - x) - (A + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
    let c3 = 1.0 - c0 - c1 - c2;
    [c0, c1, c2, c3]
}

const COEF_SCALE: f32 = 2048.0; // INTER_RESIZE_COEF_SCALE

/// Source index and fractional part for one destination coordinate.
fn src_coord(d: usize, scale: f64, inv_scale: f64, area_mode: bool) -> (i64, f32) {
    if !area_mode {
        let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
        let s = (f as f64).floor() as i64;
        (s, f - s as f32)
    } else {
        let s = floor_i(d as f64 * scale);
        let f = ((d + 1) as f64 - (s + 1) as f64 * inv_scale) as f32;
        let f = if f <= 0.0 { 0.0 } else { f - f.floor() };
        (s, f)
    }
}

/// `resizeGeneric_` for 8-bit images with INTER_LINEAR, INTER_CUBIC, or
/// INTER_AREA when upscaling (which OpenCV runs as a linear filter with
/// "area" coefficients).
#[allow(clippy::too_many_arguments)]
fn resize_generic(
    src: &Img,
    dw: usize,
    dh: usize,
    mode: Inter,
    scale_x: f64,
    scale_y: f64,
    inv_scale_x: f64,
    inv_scale_y: f64,
) -> Img {
    let cn = src.channels;
    let area_mode = mode == Inter::Area;
    let cubic = mode == Inter::Cubic;
    let ksize: usize = if cubic { 4 } else { 2 };
    let ksize2 = (ksize / 2) as i64;
    let sw = src.width as i64;
    let sh = src.height as i64;

    // Horizontal tables.
    let mut xmin = 0usize;
    let mut xmax = dw;
    let mut xofs = vec![0i64; dw];
    let mut ialpha = vec![0i32; dw * ksize];
    for dx in 0..dw {
        let (mut sx, mut fx) = src_coord(dx, scale_x, inv_scale_x, area_mode);
        if sx < ksize2 - 1 {
            xmin = dx + 1;
            if sx < 0 && !cubic {
                fx = 0.0;
                sx = 0;
            }
        }
        if sx + ksize2 >= sw {
            xmax = xmax.min(dx);
            if sx >= sw - 1 && !cubic {
                fx = 0.0;
                sx = sw - 1;
            }
        }
        xofs[dx] = sx;
        let cbuf: [f32; 4] = if cubic {
            cubic_coeffs(fx)
        } else {
            [1.0 - fx, fx, 0.0, 0.0]
        };
        for k in 0..ksize {
            ialpha[dx * ksize + k] = sat_i16_f32(cbuf[k] * COEF_SCALE) as i32;
        }
    }

    // Vertical tables.
    let mut yofs = vec![0i64; dh];
    let mut ibeta = vec![0i32; dh * ksize];
    for dy in 0..dh {
        let (sy, fy) = src_coord(dy, scale_y, inv_scale_y, area_mode);
        yofs[dy] = sy;
        let cbuf: [f32; 4] = if cubic {
            cubic_coeffs(fy)
        } else {
            [1.0 - fy, fy, 0.0, 0.0]
        };
        for k in 0..ksize {
            ibeta[dy * ksize + k] = sat_i16_f32(cbuf[k] * COEF_SCALE) as i32;
        }
    }

    // Horizontal pass on one source row -> dw*cn ints.
    let hresize = |row: &[u8]| -> Vec<i32> {
        let mut d = vec![0i32; dw * cn];
        for dx in 0..dw {
            let a = &ialpha[dx * ksize..dx * ksize + ksize];
            let sx = xofs[dx];
            for c in 0..cn {
                let px = |x: i64| row[(x as usize) * cn + c] as i32;
                let v = if cubic {
                    if dx < xmin || dx >= xmax {
                        let mut v = 0i32;
                        for (j, &aj) in a.iter().enumerate() {
                            let sxj = (sx - 1 + j as i64).clamp(0, sw - 1);
                            v += px(sxj) * aj;
                        }
                        v
                    } else {
                        px(sx - 1) * a[0] + px(sx) * a[1] + px(sx + 1) * a[2] + px(sx + 2) * a[3]
                    }
                } else if dx < xmax {
                    px(sx) * a[0] + px(sx + 1) * a[1]
                } else {
                    px(sx) * COEF_SCALE as i32
                };
                d[dx * cn + c] = v;
            }
        }
        d
    };

    let width = dw * cn;
    let mut cache: Vec<Option<Vec<i32>>> = vec![None; src.height];
    let mut dst = Img::new(dw, dh, cn);
    for dy in 0..dh {
        let sy0 = yofs[dy];
        let mut rows: Vec<&[i32]> = Vec::with_capacity(ksize);
        let mut idx = [0usize; 4];
        for k in 0..ksize {
            let sy = sy0 - ksize2 + 1 + k as i64;
            let sy = if sy >= 0 {
                if sy < sh {
                    sy
                } else {
                    sh - 1
                }
            } else {
                0
            } as usize;
            if cache[sy].is_none() {
                cache[sy] = Some(hresize(src.row(sy)));
            }
            idx[k] = sy;
        }
        for &i in idx.iter().take(ksize) {
            rows.push(cache[i].as_deref().unwrap());
        }
        let b = &ibeta[dy * ksize..dy * ksize + ksize];
        let d = &mut dst.data[dy * width..(dy + 1) * width];
        if cubic {
            // VResizeCubicVec_32s8u (SIMD, float) on blocks of 8 values,
            // then the fixed-point scalar loop for the tail.
            let scale = 1.0f32 / (COEF_SCALE * COEF_SCALE);
            let bf = [
                b[0] as f32 * scale,
                b[1] as f32 * scale,
                b[2] as f32 * scale,
                b[3] as f32 * scale,
            ];
            let simd_end = if width >= 8 { width - width % 8 } else { 0 };
            for x in 0..simd_end {
                let s3 = rows[3][x] as f32 * bf[3];
                let s2 = rows[2][x] as f32 * bf[2] + s3;
                let s1 = rows[1][x] as f32 * bf[1] + s2;
                let s0 = rows[0][x] as f32 * bf[0] + s1;
                // v_round -> int32, v_pack -> int16 (saturating), v_pack_u -> uint8.
                let r = s0.round_ties_even().clamp(i32::MIN as f32, i32::MAX as f32) as i64;
                d[x] = sat_u8_i32(r.clamp(i16::MIN as i64, i16::MAX as i64));
            }
            for x in simd_end..width {
                let v = rows[0][x] as i64 * b[0] as i64
                    + rows[1][x] as i64 * b[1] as i64
                    + rows[2][x] as i64 * b[2] as i64
                    + rows[3][x] as i64 * b[3] as i64;
                d[x] = sat_u8_i32((v + (1 << 21)) >> 22);
            }
        } else {
            let (b0, b1) = (b[0], b[1]);
            for x in 0..width {
                let v = ((b0 * (rows[0][x] >> 4)) >> 16) + ((b1 * (rows[1][x] >> 4)) >> 16) + 2;
                d[x] = sat_u8_i32((v >> 2) as i64);
            }
        }
        // Free rows that will not be used again (rows only move downwards).
        let keep_from = (sy0 - ksize2 + 1).max(0) as usize;
        for c in cache.iter_mut().take(keep_from) {
            *c = None;
        }
    }
    dst
}

// ---------------------------------------------------------------------------
// Perspective
// ---------------------------------------------------------------------------

/// `LUImpl` from OpenCV (Gaussian elimination with partial pivoting),
/// solving `a * x = b` in place; returns false if singular.
fn lu_solve(a: &mut [[f64; 8]; 8], b: &mut [f64; 8]) -> bool {
    let m = 8;
    let eps = f64::EPSILON * 10.0;
    for i in 0..m {
        let mut k = i;
        for j in i + 1..m {
            if a[j][i].abs() > a[k][i].abs() {
                k = j;
            }
        }
        if a[k][i].abs() < eps {
            return false;
        }
        if k != i {
            for j in i..m {
                let t = a[i][j];
                a[i][j] = a[k][j];
                a[k][j] = t;
            }
            b.swap(i, k);
        }
        let d = -1.0 / a[i][i];
        for j in i + 1..m {
            let alpha = a[j][i] * d;
            for k in i + 1..m {
                a[j][k] += alpha * a[i][k];
            }
            b[j] += alpha * b[i];
        }
    }
    for i in (0..m).rev() {
        let mut s = b[i];
        for k in i + 1..m {
            s -= a[i][k] * b[k];
        }
        b[i] = s / a[i][i];
    }
    true
}

/// `cv2.getPerspectiveTransform(src, dst)` (points are `float32`, as in
/// numpy, solved with DECOMP_LU). Returns the row-major 3x3 matrix.
pub fn get_perspective_transform(src: &[[f32; 2]; 4], dst: &[[f32; 2]; 4]) -> Option<[f64; 9]> {
    let mut a = [[0f64; 8]; 8];
    let mut b = [0f64; 8];
    for i in 0..4 {
        let (sx, sy) = (src[i][0], src[i][1]);
        let (dx, dy) = (dst[i][0], dst[i][1]);
        a[i][0] = sx as f64;
        a[i + 4][3] = sx as f64;
        a[i][1] = sy as f64;
        a[i + 4][4] = sy as f64;
        a[i][2] = 1.0;
        a[i + 4][5] = 1.0;
        a[i][6] = (-sx * dx) as f64;
        a[i][7] = (-sy * dx) as f64;
        a[i + 4][6] = (-sx * dy) as f64;
        a[i + 4][7] = (-sy * dy) as f64;
        b[i] = dx as f64;
        b[i + 4] = dy as f64;
    }
    if !lu_solve(&mut a, &mut b) {
        return None;
    }
    Some([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], 1.0])
}

/// `cv::invert` of a 3x3 matrix with DECOMP_LU (closed form in OpenCV).
pub fn invert3(s: &[f64; 9]) -> Option<[f64; 9]> {
    let m = |r: usize, c: usize| s[r * 3 + c];
    let det = m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1))
        - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0))
        + m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0));
    if det == 0.0 {
        return None;
    }
    let d = 1.0 / det;
    Some([
        (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1)) * d,
        (m(0, 2) * m(2, 1) - m(0, 1) * m(2, 2)) * d,
        (m(0, 1) * m(1, 2) - m(0, 2) * m(1, 1)) * d,
        (m(1, 2) * m(2, 0) - m(1, 0) * m(2, 2)) * d,
        (m(0, 0) * m(2, 2) - m(0, 2) * m(2, 0)) * d,
        (m(0, 2) * m(1, 0) - m(0, 0) * m(1, 2)) * d,
        (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0)) * d,
        (m(0, 1) * m(2, 0) - m(0, 0) * m(2, 1)) * d,
        (m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0)) * d,
    ])
}

/// Fused multiply-add as OpenCV's `v_fma` on AVX2/NEON (single rounding).
#[inline]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

/// `cv2.warpPerspective(src, M, (dw, dh))` with INTER_LINEAR and a black
/// constant border, as implemented since OpenCV 4.11 / 5.x
/// (`warpPerspectiveLinearInvoker_8UC3` in `warp_kernels.simd.hpp`, AVX2
/// build used by the x86-64 wheels): source coordinates and bilinear weights
/// in `f32` with fused multiply-adds, the vectorised part 16 pixels at a
/// time, round half to even at the end. This is the portable OpenCV code;
/// x86 wheels may route the call to Intel IPP instead, which differs by
/// one level on a few pixels (see `tools/make_reference.py`).
/// `m` maps source to destination (it is inverted here, as OpenCV does
/// without WARP_INVERSE_MAP).
pub fn warp_perspective(src: &Img, m: &[f64; 9], dw: usize, dh: usize) -> Option<Img> {
    let mi = invert3(m)?;
    let mf: [f32; 9] = std::array::from_fn(|i| mi[i] as f32);
    let cn = src.channels;
    let (sw, sh) = (src.width as i64, src.height as i64);
    let mut dst = Img::new(dw, dh, cn);
    const UF: usize = 16; // 2 x 8 lanes of f32 (AVX2)
    let fetch = |ix: i64, iy: i64, c: usize| -> f32 {
        if ix >= 0 && iy >= 0 && ix < sw && iy < sh {
            src.data[((iy * sw + ix) as usize) * cn + c] as f32
        } else {
            0.0
        }
    };
    for y in 0..dh {
        let yf = y as f32;
        // Per-row constants of the vector path (scalar float expressions).
        let m_x = yf * mf[1] + mf[2];
        let m_y = yf * mf[4] + mf[5];
        let m_w = yf * mf[7] + mf[8];
        let vec_end = (dw / UF) * UF;
        for x in 0..dw {
            let xf = x as f32;
            let (sx, sy) = if x < vec_end {
                let w = fma(mf[6], xf, m_w);
                (fma(mf[0], xf, m_x) / w, fma(mf[3], xf, m_y) / w)
            } else {
                // Scalar tail, `x*M[0] + y*M[1] + M[2]` as the AVX2 build
                // contracts it: fma(x, M0, y*M1) + M2.
                let w = fma(xf, mf[6], yf * mf[7]) + mf[8];
                (
                    (fma(xf, mf[0], yf * mf[1]) + mf[2]) / w,
                    (fma(xf, mf[3], yf * mf[4]) + mf[5]) / w,
                )
            };
            let ix = sx.floor() as i64;
            let iy = sy.floor() as i64;
            let ax = sx - ix as f32;
            let ay = sy - iy as f32;
            let out = &mut dst.data[(y * dw + x) * cn..(y * dw + x + 1) * cn];
            if ix + 1 < 0 || ix + 1 > sw || iy + 1 < 0 || iy + 1 > sh {
                out.iter_mut().for_each(|v| *v = 0);
                continue;
            }
            for (c, o) in out.iter_mut().enumerate() {
                let p00 = fetch(ix, iy, c);
                let p01 = fetch(ix + 1, iy, c);
                let p10 = fetch(ix, iy + 1, c);
                let p11 = fetch(ix + 1, iy + 1, c);
                let v0 = fma(ax, p01 - p00, p00);
                let v1 = fma(ax, p11 - p10, p10);
                *o = sat_u8_f32(fma(ay, v1 - v0, v0));
            }
        }
    }
    Some(dst)
}

// ---------------------------------------------------------------------------
// Cell preprocessing
// ---------------------------------------------------------------------------

/// `borderInterpolate(p, len, BORDER_REFLECT_101)`.
#[inline]
fn reflect101(p: i64, len: i64) -> usize {
    if len == 1 {
        return 0;
    }
    let mut p = p;
    loop {
        if p < 0 {
            p = -p;
        } else if p >= len {
            p = 2 * len - p - 2;
        } else {
            return p as usize;
        }
    }
}

/// `cv2.createCLAHE(clipLimit, (tiles_x, tiles_y)).apply(gray)`.
pub fn clahe(src: &Img, clip_limit: f64, tiles_x: usize, tiles_y: usize) -> Img {
    assert_eq!(src.channels, 1);
    let (w, h) = (src.width, src.height);
    // Pad (bottom/right, BORDER_REFLECT_101) unless both sides divide.
    let (ext_w, ext_h) = if w % tiles_x == 0 && h % tiles_y == 0 {
        (w, h)
    } else {
        (w + tiles_x - w % tiles_x, h + tiles_y - h % tiles_y)
    };
    let ext_px = |x: usize, y: usize| -> u8 {
        let xs = reflect101(x as i64, w as i64);
        let ys = reflect101(y as i64, h as i64);
        src.data[ys * w + xs]
    };
    let tw = ext_w / tiles_x;
    let th = ext_h / tiles_y;
    let tile_total = (tw * th) as f64;
    let lut_scale = (255.0f64 / tile_total) as f32;
    let mut clip = 0i64;
    if clip_limit > 0.0 {
        clip = ((clip_limit * tile_total / 256.0) as i64).max(1);
    }

    let mut lut = vec![0u8; tiles_x * tiles_y * 256];
    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let mut hist = [0i64; 256];
            for y in ty * th..(ty + 1) * th {
                for x in tx * tw..(tx + 1) * tw {
                    hist[ext_px(x, y) as usize] += 1;
                }
            }
            if clip > 0 {
                let mut clipped = 0i64;
                for v in hist.iter_mut() {
                    if *v > clip {
                        clipped += *v - clip;
                        *v = clip;
                    }
                }
                let batch = clipped / 256;
                let mut residual = clipped - batch * 256;
                for v in hist.iter_mut() {
                    *v += batch;
                }
                if residual != 0 {
                    let step = (256 / residual).max(1) as usize;
                    let mut i = 0usize;
                    while i < 256 && residual > 0 {
                        hist[i] += 1;
                        i += step;
                        residual -= 1;
                    }
                }
            }
            let base = (ty * tiles_x + tx) * 256;
            let mut sum = 0i64;
            for i in 0..256 {
                sum += hist[i];
                lut[base + i] = sat_u8_f32(sum as f32 * lut_scale);
            }
        }
    }

    let inv_tw = 1.0f32 / tw as f32;
    let inv_th = 1.0f32 / th as f32;
    let mut ind1 = vec![0usize; w];
    let mut ind2 = vec![0usize; w];
    let mut xa = vec![0f32; w];
    let mut xa1 = vec![0f32; w];
    for x in 0..w {
        let txf = x as f32 * inv_tw - 0.5;
        let tx1 = txf.floor() as i64;
        let tx2 = tx1 + 1;
        xa[x] = txf - tx1 as f32;
        xa1[x] = 1.0 - xa[x];
        ind1[x] = tx1.max(0) as usize * 256;
        ind2[x] = (tx2.min(tiles_x as i64 - 1)) as usize * 256;
    }
    let mut dst = Img::new(w, h, 1);
    for y in 0..h {
        let tyf = y as f32 * inv_th - 0.5;
        let ty1 = tyf.floor() as i64;
        let ty2 = ty1 + 1;
        let ya = tyf - ty1 as f32;
        let ya1 = 1.0 - ya;
        let p1 = ty1.max(0) as usize * tiles_x * 256;
        let p2 = ty2.min(tiles_y as i64 - 1) as usize * tiles_x * 256;
        for x in 0..w {
            let v = src.data[y * w + x] as usize;
            let (i1, i2) = (ind1[x] + v, ind2[x] + v);
            let res = (lut[p1 + i1] as f32 * xa1[x] + lut[p1 + i2] as f32 * xa[x]) * ya1
                + (lut[p2 + i1] as f32 * xa1[x] + lut[p2 + i2] as f32 * xa[x]) * ya;
            dst.data[y * w + x] = sat_u8_f32(res);
        }
    }
    dst
}

/// `cv2.GaussianBlur(gray, (3, 3), 0)`: kernel [1 2 1]/4 in both directions,
/// BORDER_REFLECT_101, exact fixed-point rounding.
pub fn gaussian_blur3(src: &Img) -> Img {
    assert_eq!(src.channels, 1);
    let (w, h) = (src.width, src.height);
    let mut dst = Img::new(w, h, 1);
    let px =
        |x: i64, y: i64| src.data[reflect101(y, h as i64) * w + reflect101(x, w as i64)] as u32;
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let row = |yy: i64| px(x - 1, yy) + 2 * px(x, yy) + px(x + 1, yy);
            let s = row(y - 1) + 2 * row(y) + row(y + 1);
            dst.data[y as usize * w + x as usize] = ((s + 8) >> 4) as u8;
        }
    }
    dst
}
