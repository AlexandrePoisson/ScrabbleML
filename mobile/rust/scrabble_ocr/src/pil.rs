#![allow(clippy::needless_range_loop)] // index loops mirror the C++ code they reproduce
//! Pillow's `Image.resize(size, Image.BILINEAR)` for 8-bit grayscale
//! images (`libImaging/Resample.c`), which torchvision's `Resize` calls on
//! PIL images. Bit-exact: same double-precision filter coefficients, same
//! 22-bit fixed point, horizontal pass first through an 8-bit buffer.

use crate::image::Img;

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn bilinear_filter(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        1.0 - x
    } else {
        0.0
    }
}

struct Coeffs {
    ksize: usize,
    bounds: Vec<(usize, usize)>, // (xmin, count)
    kk: Vec<i32>,
}

fn precompute_coeffs(in_size: usize, out_size: usize) -> Coeffs {
    let support_base = 1.0f64; // bilinear support
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = support_base * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = vec![0i32; out_size * ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let mut xmin = (center - support + 0.5) as i64; // C cast: truncation
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i64;
        if xmax > in_size as i64 {
            xmax = in_size as i64;
        }
        xmax -= xmin;
        let mut k = vec![0f64; ksize];
        let mut ww = 0.0f64;
        for x in 0..xmax as usize {
            let w = bilinear_filter((x as f64 + xmin as f64 - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        for v in k.iter_mut().take(xmax as usize) {
            if ww != 0.0 {
                *v /= ww;
            }
        }
        for x in 0..ksize {
            let p = k[x];
            kk[xx * ksize + x] = if p < 0.0 {
                (-0.5 + p * (1u32 << PRECISION_BITS) as f64) as i32
            } else {
                (0.5 + p * (1u32 << PRECISION_BITS) as f64) as i32
            };
        }
        bounds.push((xmin as usize, xmax as usize));
    }
    Coeffs { ksize, bounds, kk }
}

#[inline]
fn clip8(v: i64) -> u8 {
    if v >= (1i64 << PRECISION_BITS << 8) {
        255
    } else if v <= 0 {
        0
    } else {
        (v >> PRECISION_BITS) as u8
    }
}

/// `Image.fromarray(gray).resize((ow, oh), Image.BILINEAR)`.
pub fn resize_bilinear(src: &Img, ow: usize, oh: usize) -> Img {
    assert_eq!(src.channels, 1);
    let (iw, ih) = (src.width, src.height);
    if iw == ow && ih == oh {
        return src.clone();
    }
    let need_h = ow != iw;
    let need_v = oh != ih;
    let ch = precompute_coeffs(iw, ow);
    let mut cv = precompute_coeffs(ih, oh);
    let half = 1i64 << (PRECISION_BITS - 1);

    let mut cur = src.clone();
    if need_h {
        let ybox_first = cv.bounds[0].0;
        let last = cv.bounds[oh - 1];
        let ybox_last = last.0 + last.1;
        for b in cv.bounds.iter_mut() {
            b.0 -= ybox_first;
        }
        let rows = ybox_last - ybox_first;
        let mut tmp = Img::new(ow, rows, 1);
        for yy in 0..rows {
            let row = src.row(yy + ybox_first);
            for xx in 0..ow {
                let (xmin, n) = ch.bounds[xx];
                let k = &ch.kk[xx * ch.ksize..];
                let mut ss = half;
                for x in 0..n {
                    ss += row[x + xmin] as i64 * k[x] as i64;
                }
                tmp.data[yy * ow + xx] = clip8(ss);
            }
        }
        cur = tmp;
    }
    if need_v {
        let w = cur.width;
        let mut out = Img::new(w, oh, 1);
        for yy in 0..oh {
            let (ymin, n) = cv.bounds[yy];
            let k = &cv.kk[yy * cv.ksize..];
            for xx in 0..w {
                let mut ss = half;
                for y in 0..n {
                    ss += cur.data[(y + ymin) * w + xx] as i64 * k[y] as i64;
                }
                out.data[yy * w + xx] = clip8(ss);
            }
        }
        cur = out;
    }
    cur
}

/// Pillow's RGB -> L conversion (ITU-R 601-2, 16-bit fixed point).
pub fn rgb_to_l(src: &Img) -> Img {
    if src.channels == 1 {
        return src.clone();
    }
    assert_eq!(src.channels, 3);
    let data = src
        .data
        .chunks_exact(3)
        .map(|p| {
            ((p[0] as u32 * 19595 + p[1] as u32 * 38470 + p[2] as u32 * 7471 + 0x8000) >> 16) as u8
        })
        .collect();
    Img::from_raw(src.width, src.height, 1, data)
}
