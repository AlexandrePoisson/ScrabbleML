//! Detect the grid corners in a photo:
//! `cargo run --release --example detect_board -- photo.jpg [x0,y0,...,x3,y3]`
//! With corners, also prints the score of that grid (to compare with a
//! hand-placed one).
use scrabble_ocr::detect::{detect_grid, grid_score, DetectOptions};
fn main() {
    let path = std::env::args().nth(1).expect("photo");
    let photo = scrabble_ocr::decode_image(&std::fs::read(path).unwrap()).unwrap();
    // DETECT_WORK / DETECT_FINE (0 = none) override the sizes.
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
    let mut opts = DetectOptions::default();
    if let Some(w) = env("DETECT_WORK") {
        opts.work_side = w;
    }
    if let Some(f) = env("DETECT_FINE") {
        opts.fine_side = if f == 0 { None } else { Some(f) };
    }
    if let Some(c) = std::env::args().nth(2) {
        let v: Vec<f64> = c.split(',').map(|x| x.parse().unwrap()).collect();
        let q = std::array::from_fn(|i| [v[2 * i], v[2 * i + 1]]);
        println!(
            "given grid: score {:.1} (work), {:.1} (fine)",
            grid_score(&photo, &q, opts.work_side),
            grid_score(&photo, &q, 1600)
        );
    }
    let t0 = std::time::Instant::now();
    let d = detect_grid(&photo, &opts);
    eprintln!("{:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    match d {
        Some(d) => println!(
            "{} (score {:.1})",
            d.corners
                .iter()
                .map(|c| format!("{:.1},{:.1}", c[0], c[1]))
                .collect::<Vec<_>>()
                .join(","),
            d.score
        ),
        None => println!("no board"),
    }
}
