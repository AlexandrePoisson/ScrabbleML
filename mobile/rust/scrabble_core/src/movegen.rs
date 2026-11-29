//! Move generation (Appel & Jacobson 1988) on the DAWG.
//!
//! Unlike the Python baseline it also finds parallel plays and hooks (plays
//! that touch the board only through cross-words), and it can add the bonus
//! for playing a full rack.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

use crate::board::{Board, CENTER, SIZE};
use crate::dawg::{letter_index, Dawg};
use crate::scoring::{score_play, Dir, Lang};

const ALL_LETTERS: u32 = (1 << 26) - 1;
pub const RACK_SIZE: usize = 7;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rules {
    /// Added when `RACK_SIZE` tiles are placed in one move (50 in official rules).
    pub bingo_bonus: i32,
}

impl Default for Rules {
    fn default() -> Self {
        Rules { bingo_bonus: 50 }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Move {
    /// Full main word: board tiles as on the board, placed tiles uppercase,
    /// placed blanks lowercase (same convention as the Python engine).
    pub word: String,
    pub row: usize,
    pub col: usize,
    pub dir: Dir,
    pub score: i32,
    /// Number of tiles taken from the rack.
    pub tiles_placed: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Rack {
    counts: [u8; 26],
    blanks: u8,
    len: usize,
}

impl Rack {
    /// Letters A-Z (any case) and '?' for a blank. Other characters are ignored.
    pub fn parse(s: &str) -> Rack {
        let mut r = Rack::default();
        for b in s.bytes() {
            if b == b'?' {
                r.blanks += 1;
                r.len += 1;
            } else if let Some(i) = letter_index(b) {
                r.counts[i as usize] += 1;
                r.len += 1;
            }
        }
        r
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

struct Ranked(Move);

impl PartialEq for Ranked {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Ranked {}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
/// Best first: higher score, then word, then position (deterministic ties).
fn best_first(a: &Move, b: &Move) -> Ordering {
    b.score
        .cmp(&a.score)
        .then_with(|| a.word.cmp(&b.word))
        .then_with(|| (a.row, a.col, a.dir as u8).cmp(&(b.row, b.col, b.dir as u8)))
}

impl Ord for Ranked {
    // The heap's top is the worst kept move.
    fn cmp(&self, o: &Self) -> Ordering {
        best_first(&self.0, &o.0)
    }
}

struct Sink {
    limit: usize,
    heap: BinaryHeap<Ranked>,
    singles: HashSet<(usize, usize, u8)>,
    total: usize,
}

impl Sink {
    fn push(&mut self, m: Move) {
        self.total += 1;
        if self.heap.len() < self.limit {
            self.heap.push(Ranked(m));
        } else if let Some(worst) = self.heap.peek() {
            if m.score > worst.0.score {
                self.heap.pop();
                self.heap.push(Ranked(m));
            }
        }
    }
}

struct LineGen<'a> {
    dawg: &'a Dawg,
    /// Board in the generation frame (transposed for vertical moves).
    frame: &'a Board,
    /// Original board, used for scoring.
    board: &'a Board,
    dir: Dir,
    lang: Lang,
    rules: Rules,
    cross: [[u32; SIZE]; SIZE],
    rack: Rack,
    row: usize,
    anchor: usize,
    word: Vec<u8>,
    placed: usize,
    sink: &'a mut Sink,
}

impl<'a> LineGen<'a> {
    fn record(&mut self, end: usize) {
        let start = end - self.word.len();
        let (row, col) = match self.dir {
            Dir::H => (self.row, start),
            Dir::V => (start, self.row),
        };
        // A single tile forms the same play in both directions: keep it once.
        if self.placed == 1 {
            let i = (0..self.word.len())
                .find(|&i| self.frame.get(self.row, start + i) == 0)
                .unwrap();
            let (pr, pc) = match self.dir {
                Dir::H => (self.row, start + i),
                Dir::V => (start + i, self.row),
            };
            if !self.sink.singles.insert((pr, pc, self.word[i])) {
                return;
            }
        }
        let Some(mut score) = score_play(self.board, &self.word, row, col, self.dir, self.lang)
        else {
            return;
        };
        if self.placed == RACK_SIZE {
            score += self.rules.bingo_bonus;
        }
        self.sink.push(Move {
            word: String::from_utf8(self.word.clone()).unwrap(),
            row,
            col,
            dir: self.dir,
            score,
            tiles_placed: self.placed,
        });
    }

    fn left_part(&mut self, node: u32, limit: usize) {
        self.extend_right(node, self.anchor, false);
        if limit == 0 || node == 0 {
            return;
        }
        for e in self.dawg.edges(node) {
            let l = e.letter as usize;
            if self.rack.counts[l] > 0 {
                self.rack.counts[l] -= 1;
                self.word.push(b'A' + e.letter);
                self.placed += 1;
                self.left_part(e.child, limit - 1);
                self.placed -= 1;
                self.word.pop();
                self.rack.counts[l] += 1;
            }
            if self.rack.blanks > 0 {
                self.rack.blanks -= 1;
                self.word.push(b'a' + e.letter);
                self.placed += 1;
                self.left_part(e.child, limit - 1);
                self.placed -= 1;
                self.word.pop();
                self.rack.blanks += 1;
            }
        }
    }

    fn extend_right(&mut self, node: u32, pos: usize, terminal: bool) {
        let cell = if pos < SIZE {
            self.frame.get(self.row, pos)
        } else {
            0
        };
        if cell != 0 {
            let Some(e) = self.dawg.step(node, letter_index(cell).unwrap()) else {
                return;
            };
            self.word.push(cell);
            self.extend_right(e.child, pos + 1, e.end_of_word);
            self.word.pop();
            return;
        }
        if terminal && pos > self.anchor {
            self.record(pos);
        }
        if pos >= SIZE || node == 0 {
            return;
        }
        let mask = self.cross[self.row][pos];
        for e in self.dawg.edges(node) {
            if mask & (1 << e.letter) == 0 {
                continue;
            }
            let l = e.letter as usize;
            if self.rack.counts[l] > 0 {
                self.rack.counts[l] -= 1;
                self.word.push(b'A' + e.letter);
                self.placed += 1;
                self.extend_right(e.child, pos + 1, e.end_of_word);
                self.placed -= 1;
                self.word.pop();
                self.rack.counts[l] += 1;
            }
            if self.rack.blanks > 0 {
                self.rack.blanks -= 1;
                self.word.push(b'a' + e.letter);
                self.placed += 1;
                self.extend_right(e.child, pos + 1, e.end_of_word);
                self.placed -= 1;
                self.word.pop();
                self.rack.blanks += 1;
            }
        }
    }
}

/// For each empty cell of `frame`, the letters that form a valid vertical
/// cross-word there (all letters when there are no vertical neighbours).
fn cross_checks(dawg: &Dawg, frame: &Board) -> [[u32; SIZE]; SIZE] {
    let mut out = [[0u32; SIZE]; SIZE];
    let mut up: Vec<u8> = Vec::with_capacity(SIZE);
    let mut down: Vec<u8> = Vec::with_capacity(SIZE);
    for r in 0..SIZE {
        for c in 0..SIZE {
            if frame.get(r, c) != 0 {
                continue;
            }
            up.clear();
            down.clear();
            let mut rr = r;
            while rr > 0 && frame.get(rr - 1, c) != 0 {
                rr -= 1;
            }
            for k in rr..r {
                up.push(letter_index(frame.get(k, c)).unwrap());
            }
            let mut k = r + 1;
            while k < SIZE && frame.get(k, c) != 0 {
                down.push(letter_index(frame.get(k, c)).unwrap());
                k += 1;
            }
            if up.is_empty() && down.is_empty() {
                out[r][c] = ALL_LETTERS;
                continue;
            }
            let node = if up.is_empty() {
                dawg.root()
            } else {
                match dawg.walk(dawg.root(), &up) {
                    Some(e) => e.child,
                    None => continue,
                }
            };
            let mut mask = 0;
            for e in dawg.edges(node) {
                let ok = if down.is_empty() {
                    e.end_of_word
                } else {
                    e.child != 0 && dawg.walk(e.child, &down).is_some_and(|x| x.end_of_word)
                };
                if ok {
                    mask |= 1 << e.letter;
                }
            }
            out[r][c] = mask;
        }
    }
    out
}

fn is_anchor(frame: &Board, r: usize, c: usize, empty_board: bool) -> bool {
    if frame.get(r, c) != 0 {
        return false;
    }
    if empty_board {
        return r == CENTER && c == CENTER;
    }
    (r > 0 && frame.get(r - 1, c) != 0)
        || (r + 1 < SIZE && frame.get(r + 1, c) != 0)
        || (c > 0 && frame.get(r, c - 1) != 0)
        || (c + 1 < SIZE && frame.get(r, c + 1) != 0)
}

pub struct Generated {
    /// Best moves, highest score first.
    pub moves: Vec<Move>,
    /// Number of legal moves found (before keeping the best `limit`).
    pub total: usize,
}

/// Generate legal moves and keep the `limit` best ones.
pub fn generate(
    dawg: &Dawg,
    board: &Board,
    rack: &str,
    lang: Lang,
    rules: Rules,
    limit: usize,
) -> Generated {
    let rack = Rack::parse(rack);
    let mut sink = Sink {
        limit: limit.max(1),
        heap: BinaryHeap::new(),
        singles: HashSet::new(),
        total: 0,
    };
    if !rack.is_empty() {
        let empty_board = board.is_empty();
        let transposed = board.transposed();
        for (dir, frame) in [(Dir::H, board), (Dir::V, &transposed)] {
            let cross = cross_checks(dawg, frame);
            let mut g = LineGen {
                dawg,
                frame,
                board,
                dir,
                lang,
                rules,
                cross,
                rack,
                row: 0,
                anchor: 0,
                word: Vec::with_capacity(SIZE),
                placed: 0,
                sink: &mut sink,
            };
            for r in 0..SIZE {
                g.row = r;
                for a in 0..SIZE {
                    if !is_anchor(frame, r, a, empty_board) {
                        continue;
                    }
                    g.anchor = a;
                    if a > 0 && frame.get(r, a - 1) != 0 {
                        // Left part is fixed: the tiles already on the board.
                        let mut s = a;
                        while s > 0 && frame.get(r, s - 1) != 0 {
                            s -= 1;
                        }
                        let letters: Vec<u8> = (s..a)
                            .map(|k| letter_index(frame.get(r, k)).unwrap())
                            .collect();
                        if let Some(e) = dawg.walk(dawg.root(), &letters) {
                            g.word.clear();
                            g.word.extend((s..a).map(|k| frame.get(r, k)));
                            g.extend_right(e.child, a, false);
                            g.word.clear();
                        }
                    } else {
                        // Left part from the rack, over empty non-anchor cells only.
                        let mut limit = 0;
                        let mut k = a;
                        while k > 0
                            && frame.get(r, k - 1) == 0
                            && !is_anchor(frame, r, k - 1, empty_board)
                        {
                            limit += 1;
                            k -= 1;
                        }
                        g.word.clear();
                        g.left_part(dawg.root(), limit.min(rack.len() - 1));
                    }
                }
            }
        }
    }
    let total = sink.total;
    let mut moves: Vec<Move> = sink.heap.into_iter().map(|r| r.0).collect();
    moves.sort_by(best_first);
    Generated { moves, total }
}
