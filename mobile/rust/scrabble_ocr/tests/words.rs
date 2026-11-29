//! Dictionary correction on a real finished game with simulated misreads.

use scrabble_core::Dawg;
use scrabble_ocr::{words, Cell, ALTS};

const GAME: [&str; 15] = [
    "..FOG....BANQUE",
    "T.A....J.Y.....",
    "A.DEUXIEME..LA.",
    "UNE.R......BO..",
    "L...NUS.....T.O",
    "A..CE....V.VEUT",
    "?.KA...N.I.....",
    "D..SERMONER....",
    "ET.S...S.L....C",
    ".U.I.....L..F.H",
    "..MER...PI.ZI?I",
    "....A....R.O..E",
    "..DIT...WAGONS.",
    "...LA..P...S...",
    "....THEIERE....",
];

fn dawg() -> Dawg {
    let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../app/assets/fr_ods8.dawg");
    Dawg::from_bytes(&std::fs::read(p).unwrap()).unwrap()
}

fn sure(l: char) -> Cell {
    let mut alts = [('.', 0.0); ALTS];
    alts[0] = (l, 0.995);
    alts[1] = (if l == '.' { 'E' } else { '.' }, 1e-4);
    Cell {
        label: l,
        prob: 0.995,
        alts,
    }
}

/// The network read `wrong` with probability `p`, the truth came second.
fn misread(truth: char, wrong: char, p: f32) -> Cell {
    let mut alts = [('.', 0.0); ALTS];
    alts[0] = (wrong, p);
    alts[1] = (truth, (1.0 - p) * 0.8);
    alts[2] = ('W', (1.0 - p) * 0.2);
    Cell {
        label: wrong,
        prob: p,
        alts,
    }
}

fn board() -> Vec<Cell> {
    GAME.iter().flat_map(|r| r.chars()).map(sure).collect()
}

#[test]
fn fixes_misread_letters_and_keeps_the_rest() {
    let dawg = dawg();
    let truth = board();
    let mut cells = truth.clone();
    // BANQUE -> BANOUE, DEUXIEME -> DEUXIENE, WAGONS -> WACONS (+ a missed
    // tile read as empty).
    cells[12] = misread('Q', 'O', 0.6);
    cells[2 * 15 + 8] = misread('M', 'N', 0.7);
    cells[12 * 15 + 10] = misread('G', 'C', 0.55);
    cells[14 * 15 + 5] = misread('H', '.', 0.6);
    let c = words::correct(&mut cells, &dawg);
    let labels: String = cells.iter().map(|c| c.label).collect();
    let expected: String = truth.iter().map(|c| c.label).collect();
    assert_eq!(labels, expected, "{c:?}");
    assert_eq!(c.fixed, vec![12, 38, 190, 215]);
    // Words of the true game that are not in ODS8 stay flagged, untouched.
    assert!(c.invalid_words.contains(&"SERMONER".to_string()), "{c:?}");
}

#[test]
fn a_valid_board_is_left_alone() {
    let dawg = dawg();
    let mut cells: Vec<Cell> = std::iter::repeat_n(sure('.'), 225).collect();
    for (k, l) in "MAISON".chars().enumerate() {
        cells[7 * 15 + 4 + k] = sure(l);
    }
    let before = cells.clone();
    let c = words::correct(&mut cells, &dawg);
    assert_eq!(cells, before);
    assert!(c.fixed.is_empty() && c.doubtful.is_empty());
}

#[test]
fn blank_tiles_match_any_letter() {
    let dawg = dawg();
    let mut cells: Vec<Cell> = std::iter::repeat_n(sure('.'), 225).collect();
    for (k, l) in "MA?SON".chars().enumerate() {
        cells[7 * 15 + 4 + k] = sure(l);
    }
    let c = words::correct(&mut cells, &dawg);
    assert!(c.fixed.is_empty() && c.doubtful.is_empty(), "{c:?}");
}
