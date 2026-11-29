//! Read the photos of `pictures/labels.json`, correct the readings with the
//! dictionary and compare both to the true boards.
//!
//! cargo run --release --example correct_board -- MODEL.onnx MODEL.json DICT.dawg PICTURES_DIR

use scrabble_core::Dawg;
use scrabble_ocr::{words, BoardOcr, OcrOptions};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut ocr = BoardOcr::from_files(&a[1], &a[2]).unwrap();
    let dawg = Dawg::from_bytes(&std::fs::read(&a[3]).unwrap()).unwrap();
    let dir = std::path::Path::new(&a[4]);
    let labels: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("labels.json")).unwrap()).unwrap();
    for (game, rows) in labels["games"].as_object().unwrap() {
        let truth: String = rows
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r.as_str().unwrap())
            .collect();
        let mut cells: Vec<scrabble_ocr::Cell> = truth
            .chars()
            .map(|l| scrabble_ocr::Cell {
                label: l,
                prob: 1.0,
                alts: std::array::from_fn(|k| if k == 0 { (l, 1.0) } else { ('.', 0.0) }),
            })
            .collect();
        let c = words::correct(&mut cells, &dawg);
        println!(
            "{game}: invalid words in the true board: {:?}",
            c.invalid_words
        );
    }
    let (mut tot_read, mut tot_fixed) = (0, 0);
    for p in labels["photos"].as_array().unwrap() {
        let name = p["file"].as_str().unwrap();
        let truth: Vec<char> = labels["games"][p["game"].as_str().unwrap()]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|r| r.as_str().unwrap().chars().collect::<Vec<_>>())
            .collect();
        let c: Vec<f64> = p["corners"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let corners: [[f64; 2]; 4] = std::array::from_fn(|i| [c[2 * i], c[2 * i + 1]]);
        let photo = scrabble_ocr::decode_image(&std::fs::read(dir.join(name)).unwrap()).unwrap();
        let mut r = ocr
            .recognize(&photo, &corners, &OcrOptions::default())
            .unwrap();
        let errs =
            |cells: &[scrabble_ocr::Cell]| (0..225).filter(|&i| cells[i].label != truth[i]).count();
        let before = errs(&r.cells);
        let read = r.cells.clone();
        let t = std::time::Instant::now();
        let corr = words::correct(&mut r.cells, &dawg);
        let ms = t.elapsed().as_millis();
        let after = errs(&r.cells);
        tot_read += before;
        tot_fixed += after;
        println!(
            "{name}: turns {} errors {before} -> {after} ({} changed, {ms} ms), still invalid {:?}",
            r.quarter_turns,
            corr.fixed.len(),
            corr.invalid_words
        );
        for &i in &corr.fixed {
            println!(
                "   ({},{}) {} -> {} (truth {}) alts {:?}",
                i / 15,
                i % 15,
                read[i].label,
                r.cells[i].label,
                truth[i],
                read[i].alts
            );
        }
        for i in 0..225 {
            if r.cells[i].label != truth[i] && !corr.fixed.contains(&i) {
                println!(
                    "   miss ({},{}) {} (truth {}) alts {:?}",
                    i / 15,
                    i % 15,
                    r.cells[i].label,
                    truth[i],
                    read[i].alts
                );
            }
        }
    }
    println!("total errors {tot_read} -> {tot_fixed}");
}
