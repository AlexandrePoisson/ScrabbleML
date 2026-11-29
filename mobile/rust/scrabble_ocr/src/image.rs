//! Minimal 8-bit image buffer (interleaved, row-major, no padding).

/// 8-bit image with 1 (gray) or 3 (RGB) interleaved channels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Img {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<u8>,
}

impl Img {
    pub fn new(width: usize, height: usize, channels: usize) -> Self {
        Img {
            width,
            height,
            channels,
            data: vec![0; width * height * channels],
        }
    }

    pub fn from_raw(width: usize, height: usize, channels: usize, data: Vec<u8>) -> Self {
        assert_eq!(
            data.len(),
            width * height * channels,
            "buffer size does not match {width}x{height}x{channels}"
        );
        Img {
            width,
            height,
            channels,
            data,
        }
    }

    /// RGB image from a buffer with `channels` = 3 (RGB) or 4 (RGBA, alpha
    /// dropped) and `stride` bytes per row.
    pub fn from_interleaved(
        buf: &[u8],
        width: usize,
        height: usize,
        stride: usize,
        channels: usize,
    ) -> Self {
        assert!(channels == 3 || channels == 4);
        let mut data = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            let row = &buf[y * stride..y * stride + width * channels];
            for px in row.chunks_exact(channels) {
                data.extend_from_slice(&px[..3]);
            }
        }
        Img::from_raw(width, height, 3, data)
    }

    #[inline]
    pub fn stride(&self) -> usize {
        self.width * self.channels
    }

    #[inline]
    pub fn row(&self, y: usize) -> &[u8] {
        let s = self.stride();
        &self.data[y * s..(y + 1) * s]
    }

    #[inline]
    pub fn at(&self, x: usize, y: usize, c: usize) -> u8 {
        self.data[(y * self.width + x) * self.channels + c]
    }

    /// Copy of the rectangle `[x0, x1) x [y0, y1)` (numpy slicing semantics:
    /// bounds are clamped and an empty range gives an empty image).
    pub fn crop(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> Img {
        let x1 = x1.min(self.width).max(x0.min(self.width));
        let y1 = y1.min(self.height).max(y0.min(self.height));
        let x0 = x0.min(x1);
        let y0 = y0.min(y1);
        let (w, h, c) = (x1 - x0, y1 - y0, self.channels);
        let mut out = Vec::with_capacity(w * h * c);
        for y in y0..y1 {
            out.extend_from_slice(&self.row(y)[x0 * c..x1 * c]);
        }
        Img::from_raw(w, h, c, out)
    }
}
