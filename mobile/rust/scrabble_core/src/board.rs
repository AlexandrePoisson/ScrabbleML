//! 15×15 board, same text format as the Python engine.

pub const SIZE: usize = 15;
pub const CENTER: usize = 7;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Premium {
    None,
    DoubleLetter,
    TripleLetter,
    DoubleWord,
    TripleWord,
}

const LAYOUT: [&str; SIZE] = [
    "T..d...T...d..T",
    ".D...t...t...D.",
    "..D...d.d...D..",
    "d..D...d...D..d",
    "....D.....D....",
    ".t...t...t...t.",
    "..d...d.d...d..",
    "T..d...D...d..T",
    "..d...d.d...d..",
    ".t...t...t...t.",
    "....D.....D....",
    "d..D...d...D..d",
    "..D...d.d...D..",
    ".D...t...t...D.",
    "T..d...T...d..T",
];

#[inline]
pub fn premium(r: usize, c: usize) -> Premium {
    match LAYOUT[r].as_bytes()[c] {
        b'd' => Premium::DoubleLetter,
        b't' => Premium::TripleLetter,
        b'D' => Premium::DoubleWord,
        b'T' => Premium::TripleWord,
        _ => Premium::None,
    }
}

/// A cell holds 0 (empty), b'A'..=b'Z' (tile) or b'a'..=b'z' (blank tile).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Board {
    pub cells: [[u8; SIZE]; SIZE],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoardError {
    Shape,
    BadChar(char),
}

impl std::fmt::Display for BoardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BoardError::Shape => write!(f, "board must be 15 lines of 15 characters"),
            BoardError::BadChar(c) => write!(f, "invalid board character: {c:?}"),
        }
    }
}

impl std::error::Error for BoardError {}

impl Default for Board {
    fn default() -> Self {
        Board {
            cells: [[0; SIZE]; SIZE],
        }
    }
}

impl Board {
    pub fn empty() -> Self {
        Self::default()
    }

    /// 15 non-empty lines of 15 chars: '.' empty, 'A'-'Z' tile, 'a'-'z' blank.
    pub fn parse(s: &str) -> Result<Self, BoardError> {
        let rows: Vec<&str> = s.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        if rows.len() != SIZE {
            return Err(BoardError::Shape);
        }
        let mut b = Board::empty();
        for (r, row) in rows.iter().enumerate() {
            let chars: Vec<char> = row.chars().collect();
            if chars.len() != SIZE {
                return Err(BoardError::Shape);
            }
            for (c, ch) in chars.into_iter().enumerate() {
                b.cells[r][c] = match ch {
                    '.' => 0,
                    'A'..='Z' | 'a'..='z' => ch as u8,
                    other => return Err(BoardError::BadChar(other)),
                };
            }
        }
        Ok(b)
    }

    pub fn to_text(&self) -> String {
        let mut s = String::with_capacity(SIZE * (SIZE + 1));
        for (r, row) in self.cells.iter().enumerate() {
            if r > 0 {
                s.push('\n');
            }
            for &c in row {
                s.push(if c == 0 { '.' } else { c as char });
            }
        }
        s
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> u8 {
        self.cells[r][c]
    }

    pub fn is_empty(&self) -> bool {
        self.cells.iter().all(|row| row.iter().all(|&c| c == 0))
    }

    pub fn transposed(&self) -> Board {
        let mut t = Board::empty();
        for r in 0..SIZE {
            for c in 0..SIZE {
                t.cells[c][r] = self.cells[r][c];
            }
        }
        t
    }
}
