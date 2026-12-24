//! On-device board OCR for the ScrabbleML mobile app.
//!
//! Port of the CNN path of `src/scrabble/ocr.py` (as driven by the web app):
//! the user places the 4 corners of the 15x15 grid, the board is warped to a
//! square, cut into 225 cells, each cell is preprocessed like in Python and
//! classified by the tile CNN (`mobile/assets/models/cnn_ocr.onnx`) through
//! ONNX Runtime.
//!
//! Image processing is pure Rust (no OpenCV): [`cv`] and [`pil`] reproduce
//! the OpenCV and Pillow routines bit for bit, so the phone sees exactly the
//! 32x32 inputs that Python feeds to the network.
//!
//! ```no_run
//! # #[cfg(feature = "onnx")] {
//! use scrabble_ocr::{BoardOcr, OcrOptions};
//! let mut ocr = BoardOcr::from_files("cnn_ocr.onnx", "cnn_ocr.json").unwrap();
//! let photo = scrabble_ocr::decode_image(&std::fs::read("board.jpg").unwrap()).unwrap();
//! let corners = [[91.0, 300.0], [821.0, 301.0], [842.0, 1044.0], [59.0, 1039.0]];
//! let board = ocr.recognize(&photo, &corners, &OcrOptions::default()).unwrap();
//! println!("{}", board.to_board_string());
//! # }
//! ```

pub mod cv;
pub mod detect;
pub mod image;
mod lattice;
pub mod pil;
pub mod pipeline;
pub mod rack;
pub mod words;

#[cfg(feature = "onnx")]
pub mod classifier;
#[cfg(feature = "onnx")]
pub mod ffi;
#[cfg(feature = "onnx")]
pub use classifier::{BoardOcr, ModelInfo};

pub use crate::image::Img;

/// Options of the board pipeline. The defaults are those of the web app.
#[derive(Clone, Debug)]
pub struct OcrOptions {
    /// Reduce the photo so that its longest side is at most this many
    /// pixels before warping. `None` (the default) keeps the full
    /// resolution, as the web app does: the CNN was trained on cells cut
    /// from full-resolution photos, and reducing IMG_5002 to 1500 px turns
    /// BERLIN into BEDLIN and HAN into UAN.
    pub max_side: Option<usize>,
    /// Fraction of each cell cut on every side (`innerMargin`, 0.18).
    pub inner_margin: f64,
    /// Cells whose best probability is below this are reported empty
    /// (`cnn_min_conf`; the web app sends `minConf / 100`).
    pub min_confidence: f32,
    /// Turn the reading so that the letters stand upright when the photo
    /// was taken from another side of the board: the tiles are read in
    /// the 4 orientations and the most confident one wins.
    pub auto_orient: bool,
    /// Decide empty / occupied from the colour of the square first (beige
    /// tile or coloured board), and let the network choose only the letter:
    /// a clear tile the network read as empty gets its best letter, a clear
    /// empty square read as a letter is emptied.
    pub colour_occupancy: bool,
    /// Thickness of the tiles, in cells: the squares are cut in the plane of
    /// the tiles' faces rather than on the board (see
    /// [`pipeline::lift_corners`]). 0 cuts them on the board, like the web app.
    pub tile_height: f64,
}

impl Default for OcrOptions {
    fn default() -> Self {
        OcrOptions {
            max_side: None,
            inner_margin: 0.18,
            min_confidence: 0.0,
            auto_orient: true,
            colour_occupancy: true,
            tile_height: 0.25,
        }
    }
}

/// One classified cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    /// Network output: `'.'` empty, `'A'..='Z'`, `'?'` blank tile.
    pub label: char,
    /// Softmax probability of `label`.
    pub prob: f32,
    /// The network's [`ALTS`] best labels with their probabilities, best
    /// first (`alts[0]` is the network's own choice, before any correction).
    pub alts: [(char, f32); ALTS],
}

/// Number of labels kept per cell in [`Cell::alts`].
pub const ALTS: usize = 5;

/// The 15x15 result, row-major (row A first, column 1 first).
#[derive(Clone, Debug, PartialEq)]
pub struct BoardReading {
    pub cells: Vec<Cell>,
    /// Quarter turns (clockwise) applied to the photo's board to stand the
    /// letters upright.
    pub quarter_turns: u8,
}

impl BoardReading {
    pub fn get(&self, row: usize, col: usize) -> Cell {
        self.cells[row * pipeline::BOARD_SIZE + col]
    }

    /// 15 lines of 15 characters, `'.'` for empty cells (like
    /// `letters_grid_to_board_string`, except that blank tiles stay `'?'`).
    pub fn to_board_string(&self) -> String {
        self.cells
            .chunks(pipeline::BOARD_SIZE)
            .map(|r| r.iter().map(|c| c.label).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Errors of the OCR pipeline.
#[derive(Debug)]
pub enum OcrError {
    Image(String),
    /// Corners too close together or degenerate.
    BadCorners,
    Model(String),
}

impl std::fmt::Display for OcrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OcrError::Image(e) => write!(f, "image error: {e}"),
            OcrError::BadCorners => write!(f, "the 4 corners do not describe a board"),
            OcrError::Model(e) => write!(f, "model error: {e}"),
        }
    }
}

impl std::error::Error for OcrError {}

/// Decode a JPEG or PNG file into an RGB image, applying the EXIF
/// orientation like `cv2.imread`. The `image` crate's JPEG decoder is not
/// libjpeg-turbo: pixels can differ by a few grey levels from OpenCV's.
pub fn decode_image(bytes: &[u8]) -> Result<Img, OcrError> {
    use ::image::ImageDecoder;
    let err = |e: ::image::ImageError| OcrError::Image(e.to_string());
    let mut decoder = ::image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| OcrError::Image(e.to_string()))?
        .into_decoder()
        .map_err(err)?;
    let orientation = decoder.orientation().map_err(err)?;
    let mut img = ::image::DynamicImage::from_decoder(decoder).map_err(err)?;
    img.apply_orientation(orientation);
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok(Img::from_raw(w as usize, h as usize, 3, rgb.into_raw()))
}

/// Photo -> classifier inputs for the rack tiles. `corners` enclose the
/// tiles of the rack (any order), `slots` is the rack size (7).
pub fn rack_inputs(
    photo: &Img,
    corners: &[[f64; 2]; 4],
    opts: &OcrOptions,
    slots: usize,
    size: usize,
) -> Result<Vec<Img>, OcrError> {
    let (img, s) = match opts.max_side {
        Some(m) => pipeline::limit_size(photo, m),
        None => (photo.clone(), 1.0),
    };
    let c: [[f32; 2]; 4] =
        std::array::from_fn(|i| [(corners[i][0] * s) as f32, (corners[i][1] * s) as f32]);
    let strip = pipeline::warp_rack(&img, &c).ok_or(OcrError::BadCorners)?;
    Ok(pipeline::rack_inputs(
        &strip,
        slots,
        opts.inner_margin,
        size,
    ))
}

/// Photo -> 225 classifier inputs (32x32 gray, row-major), without the
/// network. `corners` are in `photo` pixel coordinates, in any order.
pub fn board_inputs(
    photo: &Img,
    corners: &[[f64; 2]; 4],
    opts: &OcrOptions,
    size: usize,
) -> Result<Vec<Img>, OcrError> {
    let (img, s) = match opts.max_side {
        Some(m) => pipeline::limit_size(photo, m),
        None => (photo.clone(), 1.0),
    };
    let c: [[f32; 2]; 4] =
        std::array::from_fn(|i| [(corners[i][0] * s) as f32, (corners[i][1] * s) as f32]);
    let board = pipeline::warp_board(&img, &c).ok_or(OcrError::BadCorners)?;
    Ok(pipeline::board_inputs(&board, opts.inner_margin, size))
}

/// [`board_inputs`] plus the colour evidence of a tile on each cell
/// ([`pipeline::tile_fraction`]), cut in the plane of the tiles' faces
/// ([`OcrOptions::tile_height`]).
pub fn board_inputs_and_tiles(
    photo: &Img,
    corners: &[[f64; 2]; 4],
    opts: &OcrOptions,
    size: usize,
) -> Result<(Vec<Img>, Vec<f32>), OcrError> {
    let corners = if opts.tile_height > 0.0 {
        pipeline::lift_corners(corners, photo.width, photo.height, opts.tile_height)
            .unwrap_or(*corners)
    } else {
        *corners
    };
    let (img, s) = match opts.max_side {
        Some(m) => pipeline::limit_size(photo, m),
        None => (photo.clone(), 1.0),
    };
    let c: [[f32; 2]; 4] =
        std::array::from_fn(|i| [(corners[i][0] * s) as f32, (corners[i][1] * s) as f32]);
    let board = pipeline::warp_board(&img, &c).ok_or(OcrError::BadCorners)?;
    Ok((
        pipeline::board_inputs(&board, opts.inner_margin, size),
        pipeline::board_tile_fractions(&board, opts.inner_margin),
    ))
}
