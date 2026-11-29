//! Dictionary correction of a board reading.
//!
//! The CNN reads each tile alone. On a real board every run of 2 or more
//! tiles, across and down, is a word of the dictionary: a reading where
//! `BANQUE` came out `BANOUE` is wrong, and the network usually had the
//! right letter as its 2nd or 3rd choice. This module changes as few,
//! as unlikely-to-be-wrong cells as it can so that the words become valid:
//!
//! * each cell may take one of its 5 best labels (an empty cell, a letter,
//!   or `?` for a blank tile, which stands for any letter);
//! * a change costs `ln p(old) - ln p(new)`; each word left invalid costs
//!   [`INVALID_WORD_COST`];
//! * greedy descent: for every invalid word, try (a) the most likely
//!   dictionary words that fit its cells' alternatives, and (b) changing 1
//!   or 2 of its cells, including emptying them or filling the empty cells
//!   at its two ends (a tile the network missed); apply the change that
//!   lowers the total cost most (crossing words included), until none does.
//!
//! Words that stay invalid are reported, for the app to highlight.

use scrabble_core::dawg::{letter_index, Dawg};

use crate::pipeline::BOARD_SIZE as N;
use crate::Cell;

/// Cost of a word that is not in the dictionary, in nats: a change is
/// worth it when it makes a word valid and the new label had at least
/// `e^-INVALID_WORD_COST` (about 1/1100) of the old one's probability.
pub const INVALID_WORD_COST: f64 = 7.0;

/// Extra cost of turning a cell into a blank tile: a blank fits any word,
/// and a game has only 2 of them.
pub const NEW_BLANK_COST: f64 = 4.0;

/// Extra cost of emptying a cell the network read as a tile: deleting a
/// letter makes almost any word valid.
pub const REMOVE_TILE_COST: f64 = 2.0;

/// Labels below this probability are not tried.
const MIN_ALT_PROB: f32 = 1e-4;

/// Outcome of [`correct`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Correction {
    /// Cells (row-major index) whose label was changed.
    pub fixed: Vec<usize>,
    /// Cells of the words that are still not in the dictionary.
    pub doubtful: Vec<usize>,
    /// Those words, as read (`?` for a blank tile).
    pub invalid_words: Vec<String>,
}

/// A run of 2+ tiles: its cells, in reading order.
fn words_in_line(labels: &[char], line: &[usize], out: &mut Vec<Vec<usize>>) {
    let mut start = 0;
    while start < line.len() {
        if labels[line[start]] == '.' {
            start += 1;
            continue;
        }
        let mut end = start;
        while end < line.len() && labels[line[end]] != '.' {
            end += 1;
        }
        if end - start >= 2 {
            out.push(line[start..end].to_vec());
        }
        start = end;
    }
}

fn row(r: usize) -> Vec<usize> {
    (0..N).map(|c| r * N + c).collect()
}

fn col(c: usize) -> Vec<usize> {
    (0..N).map(|r| r * N + c).collect()
}

/// Does some word of the dictionary match `letters` (`None` = blank)?
fn matches(dawg: &Dawg, node: u32, letters: &[Option<u8>]) -> bool {
    let Some((first, rest)) = letters.split_first() else {
        return false;
    };
    let try_edge = |l: u8| {
        dawg.step(node, l).is_some_and(|e| {
            if rest.is_empty() {
                e.end_of_word
            } else {
                matches(dawg, e.child, rest)
            }
        })
    };
    match first {
        Some(l) => try_edge(*l),
        None => (0..26).any(try_edge),
    }
}

fn is_word(dawg: &Dawg, labels: &[char], cells: &[usize]) -> bool {
    let letters: Option<Vec<Option<u8>>> = cells
        .iter()
        .map(|&i| match labels[i] {
            '?' => Some(None),
            ch => letter_index(ch as u8).map(Some),
        })
        .collect();
    letters.is_some_and(|l| matches(dawg, dawg.root(), &l))
}

/// The invalid words of the lines through `cells` (each row and column
/// counted once).
fn invalid_words_through(dawg: &Dawg, labels: &[char], cells: &[usize]) -> Vec<Vec<usize>> {
    let mut rows: Vec<usize> = cells.iter().map(|i| i / N).collect();
    let mut cols: Vec<usize> = cells.iter().map(|i| i % N).collect();
    rows.sort_unstable();
    rows.dedup();
    cols.sort_unstable();
    cols.dedup();
    let mut words = Vec::new();
    for r in rows {
        words_in_line(labels, &row(r), &mut words);
    }
    for c in cols {
        words_in_line(labels, &col(c), &mut words);
    }
    words.retain(|w| !is_word(dawg, labels, w));
    words
}

fn all_invalid_words(dawg: &Dawg, labels: &[char]) -> Vec<Vec<usize>> {
    let all: Vec<usize> = (0..N).map(|k| k * N + k).collect();
    invalid_words_through(dawg, labels, &all)
}

/// ln p of `label` for `cell`, or None if it is not one of its best.
fn log_prob(cell: &Cell, label: char) -> Option<f64> {
    cell.alts
        .iter()
        .find(|(l, p)| *l == label && *p >= MIN_ALT_PROB)
        .map(|(_, p)| (p.max(1e-9) as f64).ln())
}

/// Cost change and resulting labels of setting `changes` (cell, label).
fn delta(dawg: &Dawg, cells: &[Cell], labels: &[char], changes: &[(usize, char)]) -> f64 {
    let idx: Vec<usize> = changes.iter().map(|c| c.0).collect();
    let before = invalid_words_through(dawg, labels, &idx).len();
    let mut next = labels.to_vec();
    let mut d = 0.0;
    for &(i, l) in changes {
        let (Some(old), Some(new)) = (log_prob(&cells[i], labels[i]), log_prob(&cells[i], l))
        else {
            return f64::INFINITY;
        };
        d += old - new;
        if l == '?' {
            d += NEW_BLANK_COST;
        }
        if l == '.' && labels[i] != '.' {
            d += REMOVE_TILE_COST;
        }
        next[i] = l;
    }
    let after = invalid_words_through(dawg, &next, &idx).len();
    d + INVALID_WORD_COST * (after as f64 - before as f64)
}

/// The cells worth changing for an invalid word: its own, plus the empty
/// cells just before and after it (a tile the network missed).
fn candidates(word: &[usize]) -> Vec<usize> {
    let mut out = word.to_vec();
    let (a, b) = (word[0], word[word.len() - 1]);
    let across = b - a < N;
    let before = if across {
        (a % N > 0).then(|| a - 1)
    } else {
        (a >= N).then(|| a - N)
    };
    let after = if across {
        (b % N < N - 1).then_some(b + 1)
    } else {
        (b + N < N * N).then_some(b + N)
    };
    out.extend(before);
    out.extend(after);
    out
}

/// The `k` cheapest dictionary words that fit `word`'s cells, each cell
/// taking one of its letters (a `?` cell stays a blank). Returns the
/// changes each one needs.
fn fills(
    dawg: &Dawg,
    cells: &[Cell],
    labels: &[char],
    word: &[usize],
    k: usize,
) -> Vec<Vec<(usize, char)>> {
    // Per position: (letter index or None for blank, label, cost).
    let options: Vec<Vec<(Option<u8>, char, f64)>> = word
        .iter()
        .map(|&i| {
            if labels[i] == '?' {
                return vec![(None, '?', 0.0)];
            }
            let old = log_prob(&cells[i], labels[i]).unwrap_or(0.0);
            cells[i]
                .alts
                .iter()
                .filter(|(_, p)| *p >= MIN_ALT_PROB)
                .filter_map(|&(l, p)| {
                    let li = letter_index(l as u8)?;
                    Some((Some(li), l, old - (p.max(1e-9) as f64).ln()))
                })
                .collect()
        })
        .collect();
    // Cheapest completion of each suffix, to prune.
    let mut rest = vec![0.0; word.len() + 1];
    for p in (0..word.len()).rev() {
        let m = options[p].iter().map(|o| o.2).fold(f64::INFINITY, f64::min);
        rest[p] = rest[p + 1] + m;
    }
    let mut found: Vec<(f64, Vec<char>)> = Vec::new();
    let mut path = Vec::with_capacity(word.len());
    #[allow(clippy::too_many_arguments)]
    fn dfs(
        dawg: &Dawg,
        node: u32,
        pos: usize,
        cost: f64,
        options: &[Vec<(Option<u8>, char, f64)>],
        rest: &[f64],
        k: usize,
        path: &mut Vec<char>,
        found: &mut Vec<(f64, Vec<char>)>,
    ) {
        let bound = if found.len() == k {
            found[k - 1].0
        } else {
            INVALID_WORD_COST * 2.0
        };
        if cost + rest[pos] >= bound {
            return;
        }
        for &(li, label, c) in &options[pos] {
            let letters: Vec<u8> = match li {
                Some(l) => vec![l],
                None => (0..26).collect(),
            };
            for l in letters {
                let Some(e) = dawg.step(node, l) else {
                    continue;
                };
                path.push(label);
                if pos + 1 == options.len() {
                    if e.end_of_word {
                        found.push((cost + c, path.clone()));
                        found.sort_by(|a, b| a.0.total_cmp(&b.0));
                        found.truncate(k);
                    }
                } else {
                    dfs(
                        dawg,
                        e.child,
                        pos + 1,
                        cost + c,
                        options,
                        rest,
                        k,
                        path,
                        found,
                    );
                }
                path.pop();
                if li.is_none() && pos + 1 == options.len() && found.iter().any(|f| f.1 == *path) {
                    break;
                }
            }
        }
    }
    dfs(
        dawg,
        dawg.root(),
        0,
        0.0,
        &options,
        &rest,
        k,
        &mut path,
        &mut found,
    );
    found
        .into_iter()
        .map(|(_, w)| {
            word.iter()
                .zip(w)
                .filter(|(&i, l)| labels[i] != *l)
                .map(|(&i, l)| (i, l))
                .collect::<Vec<_>>()
        })
        .filter(|ch| !ch.is_empty())
        .collect()
}

/// Correct `cells` in place against `dawg`. A cell's label is only ever
/// replaced by one of its `alts`; `prob` follows the new label.
pub fn correct(cells: &mut [Cell], dawg: &Dawg) -> Correction {
    assert_eq!(cells.len(), N * N);
    let mut labels: Vec<char> = cells.iter().map(|c| c.label).collect();
    let original = labels.clone();
    // Each step lowers the cost by a positive amount; bound it anyway.
    for _ in 0..200 {
        let invalid = all_invalid_words(dawg, &labels);
        let mut best: Option<(f64, Vec<(usize, char)>)> = None;
        let consider = |changes: Vec<(usize, char)>,
                        best: &mut Option<(f64, Vec<(usize, char)>)>| {
            let d = delta(dawg, cells, &labels, &changes);
            if d < -1e-9 && best.as_ref().is_none_or(|b| d < b.0) {
                *best = Some((d, changes));
            }
        };
        for word in &invalid {
            for changes in fills(dawg, cells, &labels, word, 8) {
                consider(changes, &mut best);
            }
            let cand = candidates(word);
            let options: Vec<Vec<(usize, char)>> = cand
                .iter()
                .map(|&i| {
                    cells[i]
                        .alts
                        .iter()
                        .filter(|(l, p)| *l != labels[i] && *p >= MIN_ALT_PROB)
                        .map(|(l, _)| (i, *l))
                        .collect()
                })
                .collect();
            for (a, oa) in options.iter().enumerate() {
                for &x in oa {
                    consider(vec![x], &mut best);
                    for ob in &options[a + 1..] {
                        for &y in ob {
                            consider(vec![x, y], &mut best);
                        }
                    }
                }
            }
        }
        match best {
            Some((_, changes)) => {
                for (i, l) in changes {
                    labels[i] = l;
                }
            }
            None => break,
        }
    }
    let mut fixed = Vec::new();
    for (i, cell) in cells.iter_mut().enumerate() {
        if labels[i] != original[i] {
            fixed.push(i);
            cell.label = labels[i];
            cell.prob = cell
                .alts
                .iter()
                .find(|(l, _)| *l == labels[i])
                .map_or(cell.prob, |a| a.1);
        }
    }
    let invalid = all_invalid_words(dawg, &labels);
    let mut doubtful: Vec<usize> = invalid.iter().flatten().copied().collect();
    doubtful.sort_unstable();
    doubtful.dedup();
    Correction {
        fixed,
        doubtful,
        invalid_words: invalid
            .iter()
            .map(|w| w.iter().map(|&i| labels[i]).collect())
            .collect(),
    }
}
