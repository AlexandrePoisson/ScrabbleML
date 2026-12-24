//! Find and read the rack in photos:
//! `cargo run --release --example find_rack -- MODEL.onnx MODEL.json PHOTO...`

use scrabble_ocr::{decode_image, pipeline, BoardOcr, OcrOptions};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: find_rack MODEL.onnx MODEL.json PHOTO...");
        std::process::exit(2);
    }
    let mut ocr = BoardOcr::from_files(&args[0], &args[1]).expect("model");
    for path in &args[2..] {
        let photo = decode_image(&std::fs::read(path).expect("photo")).expect("image");
        let (photo, _) = pipeline::limit_size(&photo, 2016);
        let t0 = std::time::Instant::now();
        let r = ocr
            .find_rack(&photo, [1.0, 0.0], &OcrOptions::default())
            .expect("network");
        let ms = t0.elapsed().as_millis();
        match r {
            Some(r) => {
                let probs: Vec<String> = r.tiles.iter().map(|c| format!("{:.2}", c.prob)).collect();
                println!("{path}: {} [{}] {ms} ms", r.letters(), probs.join(" "));
                println!("    {:.0?}", r.corners);
            }
            None => println!("{path}: no rack, {ms} ms"),
        }
    }
}
