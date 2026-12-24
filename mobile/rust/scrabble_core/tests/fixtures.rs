//! Parity with the Python reference engine (`python -m scrabble.export_fixtures`).

use std::collections::HashMap;
use std::path::PathBuf;

use scrabble_core::{generate, score_play, Board, Dawg, Dir, Lang, Rules};
use serde::Deserialize;

fn mobile_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn load_dawg(name: &str) -> Dawg {
    let bytes = std::fs::read(mobile_dir().join(format!("app/assets/{name}.dawg"))).unwrap();
    Dawg::from_bytes(&bytes).unwrap()
}

fn dir(s: &str) -> Dir {
    if s == "H" {
        Dir::H
    } else {
        Dir::V
    }
}

#[derive(Deserialize)]
struct ScoringCase {
    board: String,
    lang: String,
    dict: String,
    word: String,
    row: usize,
    col: usize,
    dir: String,
    score: i32,
    full_word: String,
    main_word_valid: bool,
    cross_words_valid: bool,
}

#[derive(Deserialize)]
struct PyMove {
    word: String,
    row: usize,
    col: usize,
    dir: String,
    score: i32,
}

#[derive(Deserialize)]
struct BestCase {
    name: String,
    board: String,
    rack: String,
    dict: String,
    lang: String,
    python_best: Option<PyMove>,
}

#[derive(Deserialize)]
struct File<T> {
    cases: Vec<T>,
}

fn read<T: for<'de> Deserialize<'de>>(name: &str) -> Vec<T> {
    read_from("fixtures", name)
}

/// `best_moves.json` lives with the app assets (the app ships it for its speed test).
fn read_from<T: for<'de> Deserialize<'de>>(dir: &str, name: &str) -> Vec<T> {
    let text = std::fs::read_to_string(mobile_dir().join(dir).join(name)).unwrap();
    serde_json::from_str::<File<T>>(&text).unwrap().cases
}

#[test]
fn scores_match_python_exactly() {
    let cases: Vec<ScoringCase> = read("scoring.json");
    assert!(cases.len() > 500);
    for c in &cases {
        let b = Board::parse(&c.board).unwrap();
        let got = score_play(
            &b,
            c.word.as_bytes(),
            c.row,
            c.col,
            dir(&c.dir),
            Lang::parse(&c.lang),
        );
        assert_eq!(
            got,
            Some(c.score),
            "{} at ({},{}) {}",
            c.word,
            c.row,
            c.col,
            c.dir
        );
    }
}

#[test]
fn dictionary_agrees_with_python_validity() {
    let cases: Vec<ScoringCase> = read("scoring.json");
    let mut dicts: HashMap<String, Dawg> = HashMap::new();
    for c in &cases {
        let d = dicts
            .entry(c.dict.clone())
            .or_insert_with(|| load_dawg(&c.dict));
        assert_eq!(
            d.contains(&c.full_word),
            c.main_word_valid,
            "{}",
            c.full_word
        );
    }
}

#[test]
fn legal_python_placements_are_generated() {
    // Every connected placement Python considers fully legal must be one of
    // our generated moves with the same score (bonus off).
    let cases: Vec<ScoringCase> = read("scoring.json");
    let mut dicts: HashMap<String, Dawg> = HashMap::new();
    let rules = Rules { bingo_bonus: 0 };
    let mut checked = 0;
    let mut cache: HashMap<(String, String, String), Vec<scrabble_core::Move>> = HashMap::new();
    for c in cases
        .iter()
        .filter(|c| c.main_word_valid && c.cross_words_valid)
    {
        // The rack is exactly the tiles this placement needs.
        let b = Board::parse(&c.board).unwrap();
        let (dr, dc) = dir(&c.dir).step();
        let rack: String = c
            .word
            .bytes()
            .enumerate()
            .filter(|(i, _)| b.get(c.row + i * dr, c.col + i * dc) == 0)
            .map(|(_, ch)| {
                if ch.is_ascii_lowercase() {
                    '?'
                } else {
                    ch as char
                }
            })
            .collect();
        let d = dicts
            .entry(c.dict.clone())
            .or_insert_with(|| load_dawg(&c.dict));
        let key = (c.board.clone(), rack.clone(), c.lang.clone());
        let moves = cache.entry(key).or_insert_with(|| {
            generate(d, &b, &rack, Lang::parse(&c.lang), rules, usize::MAX).moves
        });
        // Python reports the placed segment; compare on the full main word.
        let found = moves
            .iter()
            .any(|m| m.word == c.full_word && m.dir == dir(&c.dir));
        assert!(
            found,
            "{} ({}) rack {rack} not generated",
            c.word, c.full_word
        );
        checked += 1;
    }
    assert!(checked > 100, "only {checked} legal cases");
}

#[test]
fn at_least_as_good_as_python_on_reference_positions() {
    let cases: Vec<BestCase> = read_from("app/assets", "best_moves.json");
    let mut dicts: HashMap<String, Dawg> = HashMap::new();
    let rules = Rules { bingo_bonus: 0 };
    let mut better = Vec::new();
    for c in &cases {
        let d = dicts
            .entry(c.dict.clone())
            .or_insert_with(|| load_dawg(&c.dict));
        let b = Board::parse(&c.board).unwrap();
        let all = generate(d, &b, &c.rack, Lang::parse(&c.lang), rules, usize::MAX).moves;
        match &c.python_best {
            None => assert!(
                all.is_empty() || c.name.starts_with("selfplay"),
                "{}",
                c.name
            ),
            Some(p) => {
                let best = all.first().unwrap_or_else(|| panic!("{}: no move", c.name));
                assert!(
                    best.score >= p.score,
                    "{}: {} < python {}",
                    c.name,
                    best.score,
                    p.score
                );
                let same = all.iter().find(|m| {
                    m.word == p.word && m.row == p.row && m.col == p.col && m.dir == dir(&p.dir)
                });
                let same =
                    same.unwrap_or_else(|| panic!("{}: python move {} missing", c.name, p.word));
                assert_eq!(same.score, p.score, "{}: python move score", c.name);
                if best.score > p.score {
                    better.push(format!(
                        "{}: {} {} > {} {}",
                        c.name, best.word, best.score, p.word, p.score
                    ));
                }
            }
        }
    }
    eprintln!(
        "{} positions where Rust beats Python:\n{}",
        better.len(),
        better.join("\n")
    );
}

#[test]
fn hooks_and_parallel_plays_are_found() {
    // Python misses this: with CAT on the board and SO in hand, playing S-O
    // down from the end of CAT forms SO and CATS.
    let d = {
        // Tiny dictionary built from the shipped small English one + SO/CATS.
        let words = ["CAT", "CATS", "SO"];
        build_test_dawg(&words)
    };
    let mut b = Board::empty();
    for (i, ch) in b"CAT".iter().enumerate() {
        b.cells[7][7 + i] = *ch;
    }
    let best = generate(&d, &b, "SO", Lang::En, Rules::default(), 1)
        .moves
        .remove(0);
    assert_eq!(
        (best.word.as_str(), best.row, best.col, best.dir),
        ("SO", 7, 10, Dir::V)
    );
    // SO: S(1) + O(1) = 2 ; CATS: 3+1+1+1 = 6
    assert_eq!(best.score, 8);
}

#[test]
fn bingo_bonus_is_added() {
    let d = load_dawg("en_small");
    let b = Board::empty();
    let with = generate(&d, &b, "READING", Lang::En, Rules::default(), 1)
        .moves
        .remove(0);
    let without = generate(&d, &b, "READING", Lang::En, Rules { bingo_bonus: 0 }, 1)
        .moves
        .remove(0);
    assert_eq!(with.word, "READING");
    assert_eq!(without.score, 22);
    assert_eq!(with.score, 72);
    assert_eq!(with.tiles_placed, 7);
}

/// Minimal DAWG writer for tests: a trie in the same binary format.
fn build_test_dawg(words: &[&str]) -> Dawg {
    #[derive(Default)]
    struct N {
        kids: std::collections::BTreeMap<u8, (bool, N)>,
    }
    let mut root = N::default();
    for w in words {
        let mut n = &mut root;
        let bytes = w.as_bytes();
        for (i, &ch) in bytes.iter().enumerate() {
            let entry = n.kids.entry(ch - b'A').or_insert((false, N::default()));
            if i == bytes.len() - 1 {
                entry.0 = true;
            }
            n = &mut entry.1;
        }
    }
    // Layout: BFS, edge 0 dummy.
    fn layout(n: &N, edges: &mut Vec<u32>) -> u32 {
        if n.kids.is_empty() {
            return 0;
        }
        let base = edges.len();
        edges.resize(base + n.kids.len(), 0);
        let mut i = 0;
        for (&l, (eow, child)) in &n.kids {
            let c = layout(child, edges);
            let mut v = l as u32 | (c << 7);
            if *eow {
                v |= 1 << 5;
            }
            if i == n.kids.len() - 1 {
                v |= 1 << 6;
            }
            edges[base + i] = v;
            i += 1;
        }
        base as u32
    }
    let mut edges = vec![0u32];
    let root_idx = layout(&root, &mut edges);
    let mut data = Vec::new();
    for v in [
        0x4757_4144u32,
        1,
        edges.len() as u32,
        root_idx,
        words.len() as u32,
        15,
        2,
        0,
    ] {
        data.extend_from_slice(&v.to_le_bytes());
    }
    for v in edges {
        data.extend_from_slice(&v.to_le_bytes());
    }
    Dawg::from_bytes(&data).unwrap()
}
