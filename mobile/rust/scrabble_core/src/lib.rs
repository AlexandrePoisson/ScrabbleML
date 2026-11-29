//! Offline Scrabble move engine for the ScrabbleML mobile app.
//!
//! The Python engine in `src/scrabble/` is the reference; `tests/fixtures.rs`
//! checks this crate against the JSON cases exported from it.

pub mod board;
pub mod dawg;
pub mod ffi;
pub mod lookup;
pub mod movegen;
pub mod scoring;

pub use board::Board;
pub use dawg::Dawg;
pub use movegen::{generate, Generated, Move, Rack, Rules};
pub use scoring::{score_play, Dir, Lang};

/// Dictionary + language, loaded once and reused for every move.
pub struct Engine {
    pub dawg: Dawg,
    pub lang: Lang,
    pub rules: Rules,
}

impl Engine {
    pub fn new(dawg_bytes: &[u8], lang: Lang) -> Result<Engine, dawg::DawgError> {
        Ok(Engine {
            dawg: Dawg::from_bytes(dawg_bytes)?,
            lang,
            rules: Rules::default(),
        })
    }

    /// The `limit` best moves, highest score first.
    pub fn best_moves(&self, board: &Board, rack: &str, limit: usize) -> Vec<Move> {
        generate(&self.dawg, board, rack, self.lang, self.rules, limit).moves
    }

    pub fn best_move(&self, board: &Board, rack: &str) -> Option<Move> {
        self.best_moves(board, rack, 1).into_iter().next()
    }
}
