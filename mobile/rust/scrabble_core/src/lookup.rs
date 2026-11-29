//! Dictionary queries for the app's "dictionnaire" mode: word check,
//! patterns with jokers, and anagrams of a draw.

use std::collections::{BTreeMap, BTreeSet};

use crate::dawg::{letter_index, Dawg};

/// Words matching `pattern`: letters A-Z, '?' = exactly one letter,
/// '*' = any number of letters (including none). Sorted alphabetically.
/// Returns at most `limit` words and the total number of matches.
pub fn pattern_matches(
    dawg: &Dawg,
    pattern: &str,
    limit: usize,
) -> Result<(Vec<String>, usize), String> {
    let mut pat: Vec<Option<u8>> = Vec::new(); // None = '?', Some(26) = '*'
    for b in pattern.trim().bytes() {
        match b {
            b'?' | b'.' => pat.push(None),
            b'*' => {
                if pat.last() != Some(&Some(26)) {
                    pat.push(Some(26));
                }
            }
            _ => pat.push(Some(
                letter_index(b).ok_or_else(|| format!("caractère invalide : {}", b as char))?,
            )),
        }
    }
    if pat.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let mut found = BTreeSet::new();
    let mut word = Vec::with_capacity(16);
    walk_pattern(dawg, &pat, 0, dawg.root(), false, &mut word, &mut found);
    let total = found.len();
    Ok((found.into_iter().take(limit).collect(), total))
}

fn walk_pattern(
    dawg: &Dawg,
    pat: &[Option<u8>],
    i: usize,
    node: u32,
    terminal: bool,
    word: &mut Vec<u8>,
    found: &mut BTreeSet<String>,
) {
    if i == pat.len() {
        if terminal {
            found.insert(String::from_utf8(word.clone()).unwrap());
        }
        return;
    }
    match pat[i] {
        Some(26) => {
            // '*' matches nothing ...
            walk_pattern(dawg, pat, i + 1, node, terminal, word, found);
            // ... or one more letter, staying on '*'.
            for e in dawg.edges(node) {
                word.push(b'A' + e.letter);
                walk_pattern(dawg, pat, i, e.child, e.end_of_word, word, found);
                word.pop();
            }
        }
        Some(l) => {
            if let Some(e) = dawg.step(node, l) {
                word.push(b'A' + l);
                walk_pattern(dawg, pat, i + 1, e.child, e.end_of_word, word, found);
                word.pop();
            }
        }
        None => {
            for e in dawg.edges(node) {
                word.push(b'A' + e.letter);
                walk_pattern(dawg, pat, i + 1, e.child, e.end_of_word, word, found);
                word.pop();
            }
        }
    }
}

/// Words that can be made from `letters` ('?' = joker). With `use_all`,
/// only words using every letter (classic "tirage" anagrams); otherwise
/// every word of 2+ letters. Joker letters are returned lowercase.
/// Sorted by length (longest first) then alphabetically.
pub fn anagrams(
    dawg: &Dawg,
    letters: &str,
    use_all: bool,
    limit: usize,
) -> Result<(Vec<String>, usize), String> {
    let mut counts = [0u8; 26];
    let mut blanks = 0u8;
    let mut n = 0usize;
    for b in letters.trim().bytes() {
        if b == b'?' || b == b'.' {
            blanks += 1;
        } else {
            counts[letter_index(b).ok_or_else(|| format!("caractère invalide : {}", b as char))?
                as usize] += 1;
        }
        n += 1;
    }
    if n > 15 {
        return Err("15 lettres au maximum".into());
    }
    // Keyed by the uppercase word; keep the variant with the fewest jokers.
    let mut found: BTreeMap<String, String> = BTreeMap::new();
    let mut st = AnagramState {
        dawg,
        counts,
        blanks,
        total: n,
        use_all,
        word: Vec::with_capacity(16),
        found: &mut found,
    };
    st.walk(dawg.root());
    let mut words: Vec<String> = found.into_values().collect();
    words.sort_by(|a, b| {
        b.len()
            .cmp(&a.len())
            .then_with(|| a.to_ascii_uppercase().cmp(&b.to_ascii_uppercase()))
    });
    let total = words.len();
    words.truncate(limit);
    Ok((words, total))
}

struct AnagramState<'a> {
    dawg: &'a Dawg,
    counts: [u8; 26],
    blanks: u8,
    total: usize,
    use_all: bool,
    word: Vec<u8>,
    found: &'a mut BTreeMap<String, String>,
}

impl AnagramState<'_> {
    fn record(&mut self) {
        if self.word.len() < 2 || (self.use_all && self.word.len() != self.total) {
            return;
        }
        let shown = String::from_utf8(self.word.clone()).unwrap();
        let key = shown.to_ascii_uppercase();
        let jokers = |s: &str| s.bytes().filter(u8::is_ascii_lowercase).count();
        match self.found.get(&key) {
            Some(prev) if jokers(prev) <= jokers(&shown) => {}
            _ => {
                self.found.insert(key, shown);
            }
        }
    }

    fn walk(&mut self, node: u32) {
        if node == 0 || self.word.len() == self.total {
            return;
        }
        for e in self.dawg.edges(node) {
            let l = e.letter as usize;
            if self.counts[l] > 0 {
                self.counts[l] -= 1;
                self.word.push(b'A' + e.letter);
                if e.end_of_word {
                    self.record();
                }
                self.walk(e.child);
                self.word.pop();
                self.counts[l] += 1;
            }
            if self.blanks > 0 {
                self.blanks -= 1;
                self.word.push(b'a' + e.letter);
                if e.end_of_word {
                    self.record();
                }
                self.walk(e.child);
                self.word.pop();
                self.blanks += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ods8() -> Dawg {
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/dict/fr_ods8.dawg"
        ))
        .unwrap();
        Dawg::from_bytes(&bytes).unwrap()
    }

    #[test]
    fn checks_words() {
        let d = ods8();
        assert!(d.contains("RIBLERAS"));
        assert!(d.contains("zouks"));
        assert!(!d.contains("FANEZAMU"));
        assert!(!d.contains("A")); // one-letter words are not in the DAWG
    }

    #[test]
    fn patterns() {
        let d = ods8();
        let (w, total) = pattern_matches(&d, "Z?UK", 10).unwrap();
        assert_eq!(w, vec!["ZOUK"]);
        assert_eq!(total, 1);
        let (w, total) = pattern_matches(&d, "ZOUK*", 5).unwrap();
        assert_eq!(w[0], "ZOUK");
        assert_eq!(w.len(), 5);
        assert!(total > 5);
        assert!(w.iter().all(|x| x.starts_with("ZOUK")));
        assert!(w.windows(2).all(|p| p[0] < p[1]));
        let (_, total) = pattern_matches(&d, "*", 1).unwrap();
        assert_eq!(total, d.word_count as usize);
        // '*' may match nothing; repeated stars behave like one.
        let (w, _) = pattern_matches(&d, "**ZOUKS", 10).unwrap();
        assert_eq!(w, vec!["BACHIBOUZOUKS", "MAZOUKS", "NANZOUKS", "ZOUKS"]);
        let (w, _) = pattern_matches(&d, "??", 1000).unwrap();
        assert!(w.contains(&"QI".to_string()) && w.iter().all(|x| x.len() == 2));
        assert!(pattern_matches(&d, "AB1", 10).is_err());
    }

    #[test]
    fn anagrams_of_a_draw() {
        let d = ods8();
        let (w, _) = anagrams(&d, "AEINRST", true, 50).unwrap();
        for x in [
            "ARETINS", "ARISENT", "ENTRAIS", "INERTAS", "RATINES", "RESINAT", "RETSINA", "SATINER",
            "SENTIRA", "SERINAT", "TANISER", "TARINES", "TRAINES",
        ] {
            assert!(w.contains(&x.to_string()), "{x} missing from {w:?}");
        }
        assert!(w.iter().all(|x| x.len() == 7));
        // Joker: shown lowercase, never when a real tile would do.
        let (w, _) = anagrams(&d, "ZOU?", true, 50).unwrap();
        assert!(w.contains(&"ZOUk".to_string()), "{w:?}");
        let (w, total) = anagrams(&d, "ZOUK", false, 100).unwrap();
        assert_eq!(w[0], "ZOUK");
        assert!(total >= 2);
        assert!(w
            .iter()
            .all(|x| x.len() >= 2 && x.bytes().all(|b| b.is_ascii_uppercase())));
    }
}
