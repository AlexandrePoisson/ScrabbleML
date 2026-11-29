//! Read a board from a photo, like the app will:
//!
//! ```text
//! ORT_DYLIB_PATH=/path/to/libonnxruntime.so \
//!   cargo run --release --example read_board -- photo.jpg x0,y0,x1,y1,x2,y2,x3,y3 [max_side]
//! ```
//!
//! Corners are the 4 corners of the 15x15 grid in photo pixels, any order.

use scrabble_ocr::{BoardOcr, OcrOptions};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: read_board PHOTO x0,y0,x1,y1,x2,y2,x3,y3 [max_side (0 = full)]");
        std::process::exit(2);
    }
    let c: Vec<f64> = args[2]
        .split(',')
        .map(|v| v.trim().parse().expect("corner"))
        .collect();
    assert_eq!(c.len(), 8, "8 numbers expected for the corners");
    let corners: [[f64; 2]; 4] = std::array::from_fn(|i| [c[2 * i], c[2 * i + 1]]);
    let max_side = args
        .get(3)
        .map(|v| v.parse::<usize>().expect("max_side"))
        .unwrap_or(0);
    let opts = OcrOptions {
        max_side: if max_side == 0 { None } else { Some(max_side) },
        ..OcrOptions::default()
    };

    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models");
    let mut ocr = BoardOcr::from_files(models.join("cnn_ocr.onnx"), models.join("cnn_ocr.json"))
        .expect("model");
    let t0 = std::time::Instant::now();
    let photo =
        scrabble_ocr::decode_image(&std::fs::read(&args[1]).expect("photo")).expect("decode");
    let t1 = std::time::Instant::now();
    let board = ocr.recognize(&photo, &corners, &opts).expect("ocr");
    let t2 = std::time::Instant::now();
    println!("{}", board.to_board_string());
    let unsure: Vec<String> = board
        .cells
        .iter()
        .enumerate()
        .filter(|(_, c)| c.label != '.' && c.prob < 0.8)
        .map(|(i, c)| {
            format!(
                "{}{} {} ({:.0} %)",
                (b'A' + (i / 15) as u8) as char,
                i % 15 + 1,
                c.label,
                c.prob * 100.0
            )
        })
        .collect();
    if !unsure.is_empty() {
        println!("unsure: {}", unsure.join(", "));
    }
    eprintln!(
        "decode {:.0} ms, warp + 225 cells + CNN {:.0} ms",
        (t1 - t0).as_secs_f64() * 1e3,
        (t2 - t1).as_secs_f64() * 1e3
    );
}
