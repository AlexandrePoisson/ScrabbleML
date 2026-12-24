//! C ABI used by the Flutter app through `dart:ffi` (same conventions as
//! `scrabble_core::ffi`).
//!
//! Strings are NUL-terminated UTF-8; strings returned here must be released
//! with `scrabble_ocr_string_free`. Results are JSON:
//!
//! ```json
//! {"ok":true,"micros":812000,"turns":0,"rows":["...............", ...],
//!  "probs":[0.99, ...],"alts":["E.F", ...],"read":[...],
//!  "fixed":[17, ...],"doubtful":[40, 41, ...]}
//! {"ok":false,"error":"the 4 corners do not describe a board"}
//! ```
//!
//! `rows` are 15 strings of 15 characters: `.` empty, `A`-`Z`, `?` blank.
//! `probs` are the 225 softmax probabilities, row-major, `alts` the
//! network's 3 best labels per cell. With a dictionary
//! (`scrabble_ocr_set_dictionary`), `rows` are corrected so that the words
//! are in it: `read` is the network's own reading, `fixed` the cells
//! changed, `doubtful` the cells of words still not in the dictionary
//! (row-major indices). Without one, `read` equals `rows` and both lists
//! are empty.

use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

use crate::classifier::ModelInfo;
use crate::words::Correction;
use crate::{BoardOcr, BoardReading, Img, OcrError, OcrOptions};

fn to_c(s: String) -> *mut c_char {
    CString::new(s)
        .map(CString::into_raw)
        .unwrap_or(std::ptr::null_mut())
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn error_json(msg: &str) -> String {
    format!("{{\"ok\":false,\"error\":{}}}", json_str(msg))
}

fn reading_json(
    read: &BoardReading,
    r: &BoardReading,
    c: Option<&Correction>,
    micros: u128,
) -> String {
    let rows = |r: &BoardReading| -> String {
        r.to_board_string()
            .lines()
            .map(json_str)
            .collect::<Vec<_>>()
            .join(",")
    };
    let probs: Vec<String> = r.cells.iter().map(|c| format!("{:.4}", c.prob)).collect();
    let alts: Vec<String> = r
        .cells
        .iter()
        .map(|c| json_str(&c.alts[..3].iter().map(|a| a.0).collect::<String>()))
        .collect();
    let list = |v: Option<&Vec<usize>>| -> String {
        v.map_or(String::new(), |v| {
            v.iter().map(usize::to_string).collect::<Vec<_>>().join(",")
        })
    };
    format!(
        "{{\"ok\":true,\"micros\":{micros},\"turns\":{},\"rows\":[{}],\"probs\":[{}],\"alts\":[{}],\"read\":[{}],\"fixed\":[{}],\"doubtful\":[{}]}}",
        r.quarter_turns,
        rows(r),
        probs.join(","),
        alts.join(","),
        rows(read),
        list(c.map(|c| &c.fixed)),
        list(c.map(|c| &c.doubtful)),
    )
}

unsafe fn read_str<'a>(p: *const c_char) -> Result<&'a str, String> {
    if p.is_null() {
        return Err("null string".into());
    }
    CStr::from_ptr(p)
        .to_str()
        .map_err(|_| "invalid UTF-8".to_string())
}

/// Load the tile CNN. `model` is `cnn_ocr.onnx` (bytes are copied),
/// `info_json` the content of `cnn_ocr.json`, `runtime_path` the path of
/// `libonnxruntime.so` or null to load it by name (Android: the library
/// packaged from the onnxruntime-android AAR). Returns null on failure.
///
/// # Safety
/// `model` must point to `len` readable bytes; strings must be C strings.
#[no_mangle]
pub unsafe extern "C" fn scrabble_ocr_new(
    model: *const u8,
    len: usize,
    info_json: *const c_char,
    runtime_path: *const c_char,
) -> *mut BoardOcr {
    let r = catch_unwind(AssertUnwindSafe(|| -> Result<BoardOcr, OcrError> {
        if model.is_null() {
            return Err(OcrError::Model("null model".into()));
        }
        let bytes = std::slice::from_raw_parts(model, len);
        let info = ModelInfo::parse(read_str(info_json).map_err(OcrError::Model)?)?;
        if runtime_path.is_null() {
            BoardOcr::new(bytes, info)
        } else {
            BoardOcr::with_runtime(
                read_str(runtime_path).map_err(OcrError::Model)?,
                bytes,
                info,
            )
        }
    }));
    match r {
        Ok(Ok(ocr)) => Box::into_raw(Box::new(ocr)),
        _ => std::ptr::null_mut(),
    }
}

/// Set the dictionary used to correct board readings: the bytes of a
/// `.dawg` file (copied), or null / 0 to remove it. Returns false if the
/// file is not a valid DAWG (the previous dictionary is then kept).
///
/// # Safety
/// `ocr` must come from `scrabble_ocr_new`; `data` must point to `len`
/// readable bytes.
#[no_mangle]
pub unsafe extern "C" fn scrabble_ocr_set_dictionary(
    ocr: *mut BoardOcr,
    data: *const u8,
    len: usize,
) -> bool {
    let Some(ocr) = ocr.as_mut() else {
        return false;
    };
    if data.is_null() || len == 0 {
        ocr.set_dictionary(None);
        return true;
    }
    match scrabble_core::Dawg::from_bytes(std::slice::from_raw_parts(data, len)) {
        Ok(d) => {
            ocr.set_dictionary(Some(d));
            true
        }
        Err(_) => false,
    }
}

/// # Safety
/// `ocr` must come from `scrabble_ocr_new` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn scrabble_ocr_free(ocr: *mut BoardOcr) {
    if !ocr.is_null() {
        drop(Box::from_raw(ocr));
    }
}

/// # Safety
/// `s` must come from this module and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn scrabble_ocr_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}

#[derive(Clone, Copy)]
enum Target {
    Board,
    Rack,
}

unsafe fn run(
    ocr: *mut BoardOcr,
    corners: *const f64,
    max_side: u32,
    min_confidence: f32,
    target: Target,
    photo: impl FnOnce() -> Result<Img, OcrError>,
) -> *mut c_char {
    let r = catch_unwind(AssertUnwindSafe(|| -> Result<String, OcrError> {
        let ocr = ocr
            .as_mut()
            .ok_or_else(|| OcrError::Model("null ocr".into()))?;
        if corners.is_null() {
            return Err(OcrError::BadCorners);
        }
        let c = std::slice::from_raw_parts(corners, 8);
        let corners: [[f64; 2]; 4] = std::array::from_fn(|i| [c[2 * i], c[2 * i + 1]]);
        let t0 = Instant::now();
        let img = photo()?;
        let opts = OcrOptions {
            max_side: if max_side == 0 {
                None
            } else {
                Some(max_side as usize)
            },
            min_confidence,
            ..OcrOptions::default()
        };
        Ok(match target {
            Target::Board => {
                let read = ocr.recognize(&img, &corners, &opts)?;
                let mut reading = read.clone();
                let correction = ocr.correct(&mut reading);
                reading_json(
                    &read,
                    &reading,
                    correction.as_ref(),
                    t0.elapsed().as_micros(),
                )
            }
            Target::Rack => {
                let tiles = ocr.recognize_rack(&img, &corners, &opts)?;
                let letters: String = tiles.iter().map(|c| c.label).collect();
                let probs: Vec<String> = tiles.iter().map(|c| format!("{:.4}", c.prob)).collect();
                format!(
                    "{{\"ok\":true,\"micros\":{},\"letters\":{},\"probs\":[{}]}}",
                    t0.elapsed().as_micros(),
                    json_str(&letters),
                    probs.join(",")
                )
            }
        })
    }));
    to_c(match r {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => error_json(&e.to_string()),
        Err(_) => error_json("internal error"),
    })
}

/// Read the board from decoded pixels (e.g. Flutter's `Image.toByteData`
/// with `ImageByteFormat.rawRgba`). `channels` is 3 (RGB) or 4 (RGBA, alpha
/// ignored), `stride` the bytes per row. `corners` points to 8 doubles
/// `x0, y0, ... x3, y3`: the 4 corners of the 15x15 grid in pixels, any
/// order. `max_side` 0 keeps full resolution (1500 = what the tests use).
///
/// # Safety
/// `pixels` must point to `stride * height` bytes, `corners` to 8 doubles.
#[no_mangle]
pub unsafe extern "C" fn scrabble_ocr_read_pixels(
    ocr: *mut BoardOcr,
    pixels: *const u8,
    width: u32,
    height: u32,
    stride: u32,
    channels: u32,
    corners: *const f64,
    max_side: u32,
    min_confidence: f32,
) -> *mut c_char {
    read_pixels(
        ocr,
        pixels,
        width,
        height,
        stride,
        channels,
        corners,
        max_side,
        min_confidence,
        Target::Board,
    )
}

/// Read the rack tiles from decoded pixels. Same arguments as
/// `scrabble_ocr_read_pixels`, with `corners` around the tiles of the rack.
/// Result: `{"ok":true,"micros":…,"letters":"EIRSB?","probs":[…]}`, tiles
/// left to right, empty slots dropped, `?` for a blank.
///
/// # Safety
/// Same as `scrabble_ocr_read_pixels`.
#[no_mangle]
pub unsafe extern "C" fn scrabble_ocr_read_rack_pixels(
    ocr: *mut BoardOcr,
    pixels: *const u8,
    width: u32,
    height: u32,
    stride: u32,
    channels: u32,
    corners: *const f64,
    max_side: u32,
    min_confidence: f32,
) -> *mut c_char {
    read_pixels(
        ocr,
        pixels,
        width,
        height,
        stride,
        channels,
        corners,
        max_side,
        min_confidence,
        Target::Rack,
    )
}

#[allow(clippy::too_many_arguments)]
unsafe fn read_pixels(
    ocr: *mut BoardOcr,
    pixels: *const u8,
    width: u32,
    height: u32,
    stride: u32,
    channels: u32,
    corners: *const f64,
    max_side: u32,
    min_confidence: f32,
    target: Target,
) -> *mut c_char {
    run(ocr, corners, max_side, min_confidence, target, || {
        let (w, h, s, cn) = (
            width as usize,
            height as usize,
            stride as usize,
            channels as usize,
        );
        if pixels.is_null() || !(cn == 3 || cn == 4) || w == 0 || h == 0 || s < w * cn {
            return Err(OcrError::Image("bad pixel buffer".into()));
        }
        let buf = std::slice::from_raw_parts(pixels, s * h);
        Ok(Img::from_interleaved(buf, w, h, s, cn))
    })
}

/// Same as `scrabble_ocr_read_pixels` from an encoded JPEG/PNG file (EXIF
/// orientation applied, like `cv2.imread`). Decoding the JPEG in Rust can
/// differ from libjpeg-turbo by a few grey levels; prefer the platform
/// decoder and `scrabble_ocr_read_pixels` when possible.
///
/// # Safety
/// `data` must point to `len` readable bytes, `corners` to 8 doubles.
#[no_mangle]
pub unsafe extern "C" fn scrabble_ocr_read_encoded(
    ocr: *mut BoardOcr,
    data: *const u8,
    len: usize,
    corners: *const f64,
    max_side: u32,
    min_confidence: f32,
) -> *mut c_char {
    run(
        ocr,
        corners,
        max_side,
        min_confidence,
        Target::Board,
        || {
            if data.is_null() {
                return Err(OcrError::Image("null image".into()));
            }
            crate::decode_image(std::slice::from_raw_parts(data, len))
        },
    )
}

/// Find the 15x15 grid in decoded pixels (same buffer conventions as
/// `scrabble_ocr_read_pixels`; no model needed). `work_side` is the size of
/// the reduced image searched (0 = 800), `fine_side` the size of a second,
/// precise pass (0 = none, e.g. for camera preview frames; 1600 for a
/// photo). Result:
/// `{"ok":true,"micros":…,"corners":[x0,y0,…,x3,y3],"score":…}` (corners in
/// pixels: top-left, top-right, bottom-right, bottom-left of the grid as
/// seen) or `{"ok":false,"error":"no board"}`.
///
/// # Safety
/// `pixels` must point to `stride * height` bytes.
#[no_mangle]
pub unsafe extern "C" fn scrabble_ocr_detect_pixels(
    pixels: *const u8,
    width: u32,
    height: u32,
    stride: u32,
    channels: u32,
    work_side: u32,
    fine_side: u32,
) -> *mut c_char {
    let r = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        let (w, h, s, cn) = (
            width as usize,
            height as usize,
            stride as usize,
            channels as usize,
        );
        if pixels.is_null() || !(cn == 3 || cn == 4) || w == 0 || h == 0 || s < w * cn {
            return Err("bad pixel buffer".into());
        }
        let t0 = Instant::now();
        let img = Img::from_interleaved(std::slice::from_raw_parts(pixels, s * h), w, h, s, cn);
        let opts = crate::detect::DetectOptions {
            work_side: if work_side == 0 {
                800
            } else {
                work_side as usize
            },
            fine_side: if fine_side == 0 {
                None
            } else {
                Some(fine_side as usize)
            },
        };
        let d = crate::detect::detect_grid(&img, &opts).ok_or("no board")?;
        let cs: Vec<String> = d
            .corners
            .iter()
            .flat_map(|c| [format!("{:.2}", c[0]), format!("{:.2}", c[1])])
            .collect();
        Ok(format!(
            "{{\"ok\":true,\"micros\":{},\"corners\":[{}],\"score\":{:.2}}}",
            t0.elapsed().as_micros(),
            cs.join(","),
            d.score
        ))
    }));
    to_c(match r {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => error_json(&e),
        Err(_) => error_json("internal error"),
    })
}

/// A camera frame in YUV 4:2:0, as described for `scrabble_ocr_detect_yuv420`.
struct YuvFrame {
    y: *const u8,
    u: *const u8,
    v: *const u8,
    width: usize,
    height: usize,
    y_row_stride: usize,
    uv_row_stride: usize,
    uv_pixel_stride: usize,
}

impl YuvFrame {
    /// RGB image (BT.601, video range), reduced by an integer factor to at
    /// most about `side`, and that factor.
    ///
    /// # Safety
    /// The planes must have the sizes `scrabble_ocr_detect_yuv420` asks for.
    unsafe fn to_rgb(&self, side: usize) -> Result<(Img, usize), String> {
        let (w, h) = (self.width, self.height);
        let (ys, uvs, uvp) = (self.y_row_stride, self.uv_row_stride, self.uv_pixel_stride);
        if self.y.is_null()
            || self.u.is_null()
            || self.v.is_null()
            || w < 2
            || h < 2
            || ys < w
            || uvp == 0
        {
            return Err("bad YUV frame".into());
        }
        let f = w.max(h).div_ceil(side).max(1);
        let (ow, oh) = (w / f, h / f);
        let yb = std::slice::from_raw_parts(self.y, ys * (h - 1) + w);
        let uv_len = uvs * (h / 2 - 1) + uvp * (w / 2 - 1) + 1;
        let (ub, vb) = (
            std::slice::from_raw_parts(self.u, uv_len),
            std::slice::from_raw_parts(self.v, uv_len),
        );
        let mut rgb = vec![0u8; ow * oh * 3];
        for oy in 0..oh {
            for ox in 0..ow {
                let (x0, y0) = (ox * f, oy * f);
                let mut sum = 0u32;
                for yy in y0..y0 + f {
                    for xx in x0..x0 + f {
                        sum += yb[yy * ys + xx] as u32;
                    }
                }
                let luma = sum as f32 / (f * f) as f32;
                let (cx, cy) = ((x0 + f / 2) / 2, (y0 + f / 2) / 2);
                let ci = cy.min(h / 2 - 1) * uvs + cx.min(w / 2 - 1) * uvp;
                let (cb, cr) = (ub[ci] as f32 - 128.0, vb[ci] as f32 - 128.0);
                let l = 1.164 * (luma - 16.0);
                let px = [l + 1.596 * cr, l - 0.392 * cb - 0.813 * cr, l + 2.017 * cb];
                let o = (oy * ow + ox) * 3;
                for k in 0..3 {
                    rgb[o + k] = px[k].round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Ok((Img::from_raw(ow, oh, 3, rgb), f))
    }
}

/// Find the rack in a camera frame and read its tiles. Same frame as
/// `scrabble_ocr_detect_yuv420`, at full resolution up to 1920 pixels.
/// `rotation` is the clockwise turn, in degrees, that shows the frame upright
/// (the camera's sensor orientation). Result:
/// `{"ok":true,"micros":…,"letters":"EIRSB?","probs":[…],"corners":[x0,y0,…,x3,y3]}`:
/// tiles from left to right, `?` for a blank, corners around them in frame
/// pixels (top-left, top-right, bottom-right, bottom-left as the letters are
/// read), or `{"ok":false,"error":"no rack"}`.
///
/// # Safety
/// `ocr` must come from `scrabble_ocr_new`; the planes as in
/// `scrabble_ocr_detect_yuv420`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn scrabble_ocr_find_rack_yuv420(
    ocr: *mut BoardOcr,
    y: *const u8,
    u: *const u8,
    v: *const u8,
    width: u32,
    height: u32,
    y_row_stride: u32,
    uv_row_stride: u32,
    uv_pixel_stride: u32,
    rotation: u32,
) -> *mut c_char {
    let r = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        let ocr = ocr.as_mut().ok_or("null ocr")?;
        let t0 = Instant::now();
        let frame = YuvFrame {
            y,
            u,
            v,
            width: width as usize,
            height: height as usize,
            y_row_stride: y_row_stride as usize,
            uv_row_stride: uv_row_stride as usize,
            uv_pixel_stride: uv_pixel_stride as usize,
        };
        let (img, f) = frame.to_rgb(1920)?;
        let right = match rotation % 360 {
            90 => [0.0, -1.0],
            180 => [-1.0, 0.0],
            270 => [0.0, 1.0],
            _ => [1.0, 0.0],
        };
        let rack = ocr
            .find_rack(&img, right, &OcrOptions::default())
            .map_err(|e| e.to_string())?
            .ok_or("no rack")?;
        let probs: Vec<String> = rack
            .tiles
            .iter()
            .map(|c| format!("{:.4}", c.prob))
            .collect();
        let corners: Vec<String> = rack
            .corners
            .iter()
            .flatten()
            .map(|v| format!("{:.2}", v * f as f64))
            .collect();
        Ok(format!(
            "{{\"ok\":true,\"micros\":{},\"letters\":{},\"probs\":[{}],\"corners\":[{}]}}",
            t0.elapsed().as_micros(),
            json_str(&rack.letters()),
            probs.join(","),
            corners.join(",")
        ))
    }));
    to_c(match r {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => error_json(&e),
        Err(_) => error_json("internal error"),
    })
}

/// Find the grid in a camera frame in YUV 4:2:0 (Android's
/// `ImageFormat.YUV_420_888`, as the Flutter camera plugin streams it).
/// The frame is converted to RGB (BT.601, video range) while being reduced
/// by an integer factor to at most about `work_side` (0 = 640), which is
/// all the detector needs. `previous` is null, or 8 doubles: the corners
/// found in the last frame, followed from there first (much faster; the
/// whole frame is searched again if the grid is lost). Result as
/// `scrabble_ocr_detect_pixels` plus `"tracked":true|false`, corners in
/// full-frame pixels (sensor orientation, not rotated for display).
///
/// # Safety
/// `y` must hold `y_row_stride * height` bytes; `u` and `v` the chroma
/// planes of `(height / 2)` rows of `uv_row_stride` bytes; `previous` null
/// or 8 doubles.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn scrabble_ocr_detect_yuv420(
    y: *const u8,
    u: *const u8,
    v: *const u8,
    width: u32,
    height: u32,
    y_row_stride: u32,
    uv_row_stride: u32,
    uv_pixel_stride: u32,
    work_side: u32,
    previous: *const f64,
) -> *mut c_char {
    let r = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        let t0 = Instant::now();
        let side = if work_side == 0 {
            640
        } else {
            work_side as usize
        };
        let frame = YuvFrame {
            y,
            u,
            v,
            width: width as usize,
            height: height as usize,
            y_row_stride: y_row_stride as usize,
            uv_row_stride: uv_row_stride as usize,
            uv_pixel_stride: uv_pixel_stride as usize,
        };
        let (img, f) = frame.to_rgb(side)?;
        let (ow, oh) = (img.width, img.height);
        let k = f as f64;
        let mut tracked = false;
        let mut found = None;
        if !previous.is_null() {
            let p = std::slice::from_raw_parts(previous, 8);
            let prev: [[f64; 2]; 4] = std::array::from_fn(|i| [p[2 * i] / k, p[2 * i + 1] / k]);
            found = crate::detect::track_grid(&img, &prev, ow.max(oh));
            tracked = found.is_some();
        }
        if found.is_none() {
            let opts = crate::detect::DetectOptions {
                work_side: ow.max(oh),
                fine_side: None,
            };
            found = crate::detect::detect_grid(&img, &opts);
        }
        let d = found.ok_or("no board")?;
        let cs: Vec<String> = d
            .corners
            .iter()
            .flat_map(|c| [format!("{:.2}", c[0] * k), format!("{:.2}", c[1] * k)])
            .collect();
        Ok(format!(
            "{{\"ok\":true,\"micros\":{},\"tracked\":{tracked},\"corners\":[{}],\"score\":{:.2}}}",
            t0.elapsed().as_micros(),
            cs.join(","),
            d.score
        ))
    }));
    to_c(match r {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => error_json(&e),
        Err(_) => error_json("internal error"),
    })
}
