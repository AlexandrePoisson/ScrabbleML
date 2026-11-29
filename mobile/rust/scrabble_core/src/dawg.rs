//! Reader for the binary DAWG produced by `python -m scrabble.dawg`.
//!
//! See `src/scrabble/dawg.py` for the format. A node is the index of its first
//! edge; index 0 means "no children".

pub const MAGIC: u32 = 0x4757_4144; // b"DAWG"
pub const VERSION: u32 = 1;
const HEADER_WORDS: usize = 8;
const LETTER_MASK: u32 = 0x1F;
const END_OF_WORD: u32 = 1 << 5;
const LAST_EDGE: u32 = 1 << 6;
const CHILD_SHIFT: u32 = 7;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DawgError {
    Truncated,
    BadMagic,
    UnsupportedVersion(u32),
    SizeMismatch,
    BadEdge(usize),
}

impl std::fmt::Display for DawgError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid DAWG: {self:?}")
    }
}

impl std::error::Error for DawgError {}

/// One outgoing edge of a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Edge {
    /// 0 = 'A' .. 25 = 'Z'
    pub letter: u8,
    /// The path up to and including this edge spells a word.
    pub end_of_word: bool,
    /// Child node (0 = leaf).
    pub child: u32,
}

pub struct Dawg {
    edges: Vec<u32>,
    root: u32,
    pub word_count: u32,
    pub max_word_len: u32,
    pub min_word_len: u32,
}

impl Dawg {
    pub fn from_bytes(data: &[u8]) -> Result<Self, DawgError> {
        if data.len() < HEADER_WORDS * 4 || data.len() % 4 != 0 {
            return Err(DawgError::Truncated);
        }
        let words: Vec<u32> = data
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if words[0] != MAGIC {
            return Err(DawgError::BadMagic);
        }
        if words[1] != VERSION {
            return Err(DawgError::UnsupportedVersion(words[1]));
        }
        let edge_count = words[2] as usize;
        if words.len() != HEADER_WORDS + edge_count {
            return Err(DawgError::SizeMismatch);
        }
        let edges = words[HEADER_WORDS..].to_vec();
        // Validate once so traversal never goes out of bounds.
        for (i, &e) in edges.iter().enumerate().skip(1) {
            let child = (e >> CHILD_SHIFT) as usize;
            if (e & LETTER_MASK) > 25 || child >= edge_count {
                return Err(DawgError::BadEdge(i));
            }
        }
        if let Some(&last) = edges.last() {
            if edge_count > 1 && last & LAST_EDGE == 0 {
                return Err(DawgError::BadEdge(edge_count - 1));
            }
        }
        let root = words[3];
        if root as usize >= edge_count {
            return Err(DawgError::SizeMismatch);
        }
        Ok(Dawg {
            edges,
            root,
            word_count: words[4],
            max_word_len: words[5],
            min_word_len: words[6],
        })
    }

    #[inline]
    pub fn root(&self) -> u32 {
        self.root
    }

    /// Iterate the edges of `node` (letters in increasing order).
    #[inline]
    pub fn edges(&self, node: u32) -> EdgeIter<'_> {
        EdgeIter {
            edges: &self.edges,
            pos: node as usize,
            done: node == 0,
        }
    }

    /// Follow the edge for `letter` (0..26) from `node`.
    #[inline]
    pub fn step(&self, node: u32, letter: u8) -> Option<Edge> {
        for e in self.edges(node) {
            if e.letter == letter {
                return Some(e);
            }
            if e.letter > letter {
                return None;
            }
        }
        None
    }

    /// Follow a sequence of letters (0..26). Returns the last edge taken.
    pub fn walk(&self, node: u32, letters: &[u8]) -> Option<Edge> {
        let mut cur = node;
        let mut last = None;
        for &l in letters {
            let e = self.step(cur, l)?;
            cur = e.child;
            last = Some(e);
        }
        last
    }

    /// Is `word` (ASCII letters, any case) in the dictionary?
    pub fn contains(&self, word: &str) -> bool {
        let letters: Option<Vec<u8>> = word.bytes().map(letter_index).collect();
        match letters {
            Some(l) if !l.is_empty() => self.walk(self.root, &l).is_some_and(|e| e.end_of_word),
            _ => false,
        }
    }
}

/// 'A'/'a' -> 0 .. 'Z'/'z' -> 25.
#[inline]
pub fn letter_index(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a'),
        _ => None,
    }
}

pub struct EdgeIter<'a> {
    edges: &'a [u32],
    pos: usize,
    done: bool,
}

impl Iterator for EdgeIter<'_> {
    type Item = Edge;
    #[inline]
    fn next(&mut self) -> Option<Edge> {
        if self.done {
            return None;
        }
        let e = self.edges[self.pos];
        self.pos += 1;
        self.done = e & LAST_EDGE != 0;
        Some(Edge {
            letter: (e & LETTER_MASK) as u8,
            end_of_word: e & END_OF_WORD != 0,
            child: e >> CHILD_SHIFT,
        })
    }
}
