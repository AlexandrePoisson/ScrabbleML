//! Times move generation on the reference positions.
//!
//!     cargo run --release --example bench [-- --json]
//!
//! With `--json`, prints the best move (bonus off) per position as JSON lines,
//! for independent checking by the Python engine.

use std::path::PathBuf;
use std::time::Instant;

use scrabble_core::{generate, Board, Dawg, Dir, Lang, Rules};

fn main() {
    let json = std::env::args().any(|a| a == "--json");
    let mobile = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let text = std::fs::read_to_string(mobile.join("fixtures/best_moves.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();

    let t0 = Instant::now();
    let bytes = std::fs::read(mobile.join("assets/dict/fr_ods8.dawg")).unwrap();
    let ods8 = Dawg::from_bytes(&bytes).unwrap();
    let load = t0.elapsed();

    let mut times = Vec::new();
    for c in v["cases"].as_array().unwrap() {
        let dict = c["dict"].as_str().unwrap();
        let other;
        let d = if dict == "fr_ods8" {
            &ods8
        } else {
            other = Dawg::from_bytes(
                &std::fs::read(mobile.join(format!("assets/dict/{dict}.dawg"))).unwrap(),
            )
            .unwrap();
            &other
        };
        let b = Board::parse(c["board"].as_str().unwrap()).unwrap();
        let rack = c["rack"].as_str().unwrap();
        let lang = Lang::parse(c["lang"].as_str().unwrap());
        let t = Instant::now();
        let g = generate(d, &b, rack, lang, Rules { bingo_bonus: 0 }, 1);
        let dt = t.elapsed();
        if dict == "fr_ods8" {
            times.push(dt.as_secs_f64());
        }
        let name = c["name"].as_str().unwrap();
        if json {
            if let Some(m) = g.moves.first() {
                println!(
                    "{}",
                    serde_json::json!({"name": name, "word": m.word, "row": m.row, "col": m.col,
                        "dir": if m.dir == Dir::H {"H"} else {"V"}, "score": m.score})
                );
            }
        } else {
            let best = g
                .moves
                .first()
                .map(|m| format!("{} {}", m.word, m.score))
                .unwrap_or_default();
            println!(
                "{name:24} {rack:8} {:>7} moves {:>8.2} ms  {best}",
                g.total,
                dt.as_secs_f64() * 1e3
            );
        }
    }
    if !json {
        times.sort_by(f64::total_cmp);
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        println!(
            "\nODS8 load {:.1} ms; {} positions: mean {:.2} ms, max {:.2} ms",
            load.as_secs_f64() * 1e3,
            times.len(),
            mean * 1e3,
            times.last().unwrap() * 1e3
        );
    }
}
