//! Scoring, a line-for-line port of `src/scrabble/scoring.py::compute_play_score`.

use crate::board::{premium, Board, Premium, SIZE};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    En,
    Fr,
}

impl Lang {
    pub fn parse(s: &str) -> Lang {
        // Same rule as Python: anything that is not "EN" uses French values.
        if s.eq_ignore_ascii_case("EN") {
            Lang::En
        } else {
            Lang::Fr
        }
    }
}

//                       A  B  C  D  E  F  G  H  I  J  K  L  M  N  O  P   Q  R  S  T  U  V  W  X  Y   Z
const EN: [i32; 26] = [
    1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3, 1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4, 10,
];
const FR: [i32; 26] = [
    1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 10, 1, 2, 1, 1, 3, 8, 1, 1, 1, 1, 4, 10, 10, 10, 10,
];

/// Value of a tile byte: uppercase = letter value, lowercase (blank) = 0.
#[inline]
pub fn tile_value(ch: u8, lang: Lang) -> i32 {
    match ch {
        b'A'..=b'Z' => {
            let i = (ch - b'A') as usize;
            match lang {
                Lang::En => EN[i],
                Lang::Fr => FR[i],
            }
        }
        _ => 0,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dir {
    /// Left to right along a row.
    H,
    /// Top to bottom along a column.
    V,
}

impl Dir {
    #[inline]
    pub fn step(self) -> (usize, usize) {
        match self {
            Dir::H => (0, 1),
            Dir::V => (1, 0),
        }
    }
    #[inline]
    pub fn perp(self) -> (usize, usize) {
        match self {
            Dir::H => (1, 0),
            Dir::V => (0, 1),
        }
    }
}

#[inline]
fn premium_parts(r: usize, c: usize) -> (i32, i32) {
    match premium(r, c) {
        Premium::DoubleLetter => (2, 1),
        Premium::TripleLetter => (3, 1),
        Premium::DoubleWord => (1, 2),
        Premium::TripleWord => (1, 3),
        Premium::None => (1, 1),
    }
}

/// Score a play: main word + every cross-word formed by newly placed tiles.
///
/// `word` covers the cells from (row, col) in `dir`; uppercase letters are
/// tiles, lowercase are blanks. Cells already occupied must hold the same
/// letter. Returns `None` if out of bounds, mismatched, or no tile is placed.
/// The 7-tile bonus is not included (see `Rules`).
pub fn score_play(
    board: &Board,
    word: &[u8],
    row: usize,
    col: usize,
    dir: Dir,
    lang: Lang,
) -> Option<i32> {
    if word.is_empty() {
        return None;
    }
    let (dr, dc) = dir.step();
    let (pr, pc) = dir.perp();
    let end_r = row + (word.len() - 1) * dr;
    let end_c = col + (word.len() - 1) * dc;
    if row >= SIZE || col >= SIZE || end_r >= SIZE || end_c >= SIZE {
        return None;
    }

    let mut main_sum = 0;
    let mut main_mult = 1;
    let mut cross_total = 0;
    let mut placed = 0;
    for (i, &ch) in word.iter().enumerate() {
        let r = row + i * dr;
        let c = col + i * dc;
        let existing = board.get(r, c);
        if existing != 0 {
            if !existing.eq_ignore_ascii_case(&ch) {
                return None;
            }
            main_sum += tile_value(existing, lang);
            continue;
        }
        placed += 1;
        let (lm, wm) = premium_parts(r, c);
        let letter = tile_value(ch, lang) * lm;
        main_sum += letter;
        main_mult *= wm;

        // Cross-word through this new tile.
        let mut cross_sum = 0;
        let mut has_cross = false;
        let (mut rr, mut cc) = (r as isize - pr as isize, c as isize - pc as isize);
        while rr >= 0 && cc >= 0 && board.get(rr as usize, cc as usize) != 0 {
            cross_sum += tile_value(board.get(rr as usize, cc as usize), lang);
            has_cross = true;
            rr -= pr as isize;
            cc -= pc as isize;
        }
        let (mut rr, mut cc) = (r + pr, c + pc);
        while rr < SIZE && cc < SIZE && board.get(rr, cc) != 0 {
            cross_sum += tile_value(board.get(rr, cc), lang);
            has_cross = true;
            rr += pr;
            cc += pc;
        }
        if has_cross {
            cross_total += (cross_sum + letter) * wm;
        }
    }
    if placed == 0 {
        return None;
    }
    Some(main_sum * main_mult + cross_total)
}
