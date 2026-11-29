//! C ABI used by the Flutter app through `dart:ffi`.
//!
//! Every string crossing the boundary is NUL-terminated UTF-8. Strings
//! returned by this module must be released with `scrabble_string_free`.
//! Results are JSON so the Dart side needs no struct layout:
//!
//! ```json
//! {"ok":true,"micros":612,"total":5387,
//!  "moves":[{"word":"INuK","row":3,"col":5,"dir":"V","score":45,"tiles":4}]}
//! {"ok":false,"error":"board must be 15 lines of 15 characters"}
//! ```

use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

use crate::lookup::{anagrams, pattern_matches};
use crate::{generate, Board, Dir, Engine, Lang, Rules};

fn to_c(s: String) -> *mut c_char {
    CString::new(s)
        .map(CString::into_raw)
        .unwrap_or(std::ptr::null_mut())
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn error_json(msg: &str) -> String {
    format!("{{\"ok\":false,\"error\":{}}}", json_str(msg))
}

unsafe fn read_str<'a>(p: *const c_char) -> Result<&'a str, String> {
    if p.is_null() {
        return Err("null string".into());
    }
    CStr::from_ptr(p)
        .to_str()
        .map_err(|_| "invalid UTF-8".to_string())
}

/// Load a DAWG (bytes are copied). `lang` is "FR" or "EN".
/// Returns null if the dictionary is invalid.
///
/// # Safety
/// `data` must point to `len` readable bytes; `lang` must be a C string.
#[no_mangle]
pub unsafe extern "C" fn scrabble_engine_new(
    data: *const u8,
    len: usize,
    lang: *const c_char,
) -> *mut Engine {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if data.is_null() {
            return std::ptr::null_mut();
        }
        let bytes = std::slice::from_raw_parts(data, len);
        let lang = read_str(lang).map(Lang::parse).unwrap_or(Lang::Fr);
        match Engine::new(bytes, lang) {
            Ok(e) => Box::into_raw(Box::new(e)),
            Err(_) => std::ptr::null_mut(),
        }
    }));
    result.unwrap_or(std::ptr::null_mut())
}

/// # Safety
/// `engine` must come from `scrabble_engine_new` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn scrabble_engine_free(engine: *mut Engine) {
    if !engine.is_null() {
        drop(Box::from_raw(engine));
    }
}

/// Number of words in the loaded dictionary.
///
/// # Safety
/// `engine` must come from `scrabble_engine_new`.
#[no_mangle]
pub unsafe extern "C" fn scrabble_engine_word_count(engine: *const Engine) -> u32 {
    engine.as_ref().map(|e| e.dawg.word_count).unwrap_or(0)
}

/// Best `limit` moves as JSON (see module docs). `bingo_bonus` is the bonus
/// for playing 7 tiles (50 in official rules, 0 to compare with Python).
///
/// # Safety
/// `engine` must come from `scrabble_engine_new`; `board` and `rack` must be
/// C strings. Free the result with `scrabble_string_free`.
#[no_mangle]
pub unsafe extern "C" fn scrabble_best_moves_json(
    engine: *const Engine,
    board: *const c_char,
    rack: *const c_char,
    limit: u32,
    bingo_bonus: i32,
) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let Some(engine) = engine.as_ref() else {
            return error_json("engine not loaded");
        };
        let board = match read_str(board).map(Board::parse) {
            Ok(Ok(b)) => b,
            Ok(Err(e)) => return error_json(&e.to_string()),
            Err(e) => return error_json(&e),
        };
        let rack = match read_str(rack) {
            Ok(r) => r,
            Err(e) => return error_json(&e),
        };
        let t0 = Instant::now();
        let g = generate(
            &engine.dawg,
            &board,
            rack,
            engine.lang,
            Rules { bingo_bonus },
            limit.max(1) as usize,
        );
        let micros = t0.elapsed().as_micros();
        let moves: Vec<String> = g
            .moves
            .iter()
            .map(|m| {
                format!(
                    "{{\"word\":{},\"row\":{},\"col\":{},\"dir\":\"{}\",\"score\":{},\"tiles\":{}}}",
                    json_str(&m.word),
                    m.row,
                    m.col,
                    if m.dir == Dir::H { "H" } else { "V" },
                    m.score,
                    m.tiles_placed
                )
            })
            .collect();
        format!(
            "{{\"ok\":true,\"micros\":{micros},\"total\":{},\"moves\":[{}]}}",
            g.total,
            moves.join(",")
        )
    }));
    to_c(result.unwrap_or_else(|_| error_json("internal error")))
}

/// 1 if `word` is in the dictionary, 0 if not, -1 on invalid input.
///
/// # Safety
/// `engine` must come from `scrabble_engine_new`; `word` must be a C string.
#[no_mangle]
pub unsafe extern "C" fn scrabble_word_valid(engine: *const Engine, word: *const c_char) -> i32 {
    let (Some(engine), Ok(word)) = (engine.as_ref(), read_str(word)) else {
        return -1;
    };
    let word = word.trim();
    if word.is_empty() || !word.bytes().all(|b| b.is_ascii_alphabetic()) {
        return -1;
    }
    engine.dawg.contains(word) as i32
}

/// Dictionary search as JSON: `{"ok":true,"micros":12,"total":3,"words":["..."]}`.
/// `mode`: 0 = pattern ('?' one letter, '*' any letters), 1 = anagrams using
/// all letters ('?' = joker), 2 = every word made from some of the letters.
///
/// # Safety
/// `engine` must come from `scrabble_engine_new`; `query` must be a C string.
/// Free the result with `scrabble_string_free`.
#[no_mangle]
pub unsafe extern "C" fn scrabble_search_json(
    engine: *const Engine,
    mode: i32,
    query: *const c_char,
    limit: u32,
) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let Some(engine) = engine.as_ref() else {
            return error_json("engine not loaded");
        };
        let query = match read_str(query) {
            Ok(q) => q,
            Err(e) => return error_json(&e),
        };
        let t0 = Instant::now();
        let limit = limit.max(1) as usize;
        let res = match mode {
            0 => pattern_matches(&engine.dawg, query, limit),
            1 => anagrams(&engine.dawg, query, true, limit),
            2 => anagrams(&engine.dawg, query, false, limit),
            _ => Err(format!("unknown mode {mode}")),
        };
        let micros = t0.elapsed().as_micros();
        match res {
            Ok((words, total)) => {
                let list: Vec<String> = words.iter().map(|w| json_str(w)).collect();
                format!(
                    "{{\"ok\":true,\"micros\":{micros},\"total\":{total},\"words\":[{}]}}",
                    list.join(",")
                )
            }
            Err(e) => error_json(&e),
        }
    }));
    to_c(result.unwrap_or_else(|_| error_json("internal error")))
}

/// # Safety
/// `s` must come from this module and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn scrabble_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_through_c_abi() {
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/dict/en_small.dawg"
        ))
        .unwrap();
        let lang = CString::new("EN").unwrap();
        unsafe {
            let e = scrabble_engine_new(bytes.as_ptr(), bytes.len(), lang.as_ptr());
            assert!(!e.is_null());
            let board = CString::new(vec![".".repeat(15); 15].join("\n")).unwrap();
            let rack = CString::new("READING").unwrap();
            let out = scrabble_best_moves_json(e, board.as_ptr(), rack.as_ptr(), 3, 50);
            let s = CStr::from_ptr(out).to_str().unwrap().to_string();
            scrabble_string_free(out);
            assert!(s.starts_with("{\"ok\":true"), "{s}");
            assert!(s.contains("\"word\":\"READING\""), "{s}");
            assert!(s.contains("\"score\":72"), "{s}");

            let bad = CString::new("nope").unwrap();
            let out = scrabble_best_moves_json(e, bad.as_ptr(), rack.as_ptr(), 3, 50);
            let s = CStr::from_ptr(out).to_str().unwrap().to_string();
            scrabble_string_free(out);
            assert!(s.starts_with("{\"ok\":false"), "{s}");
            scrabble_engine_free(e);
        }
        unsafe {
            assert!(scrabble_engine_new(b"junk".as_ptr(), 4, lang.as_ptr()).is_null());
        }
        unsafe {
            let e = scrabble_engine_new(bytes.as_ptr(), bytes.len(), lang.as_ptr());
            let w = CString::new("cat").unwrap();
            assert_eq!(scrabble_word_valid(e, w.as_ptr()), 1);
            let w = CString::new("CATZ").unwrap();
            assert_eq!(scrabble_word_valid(e, w.as_ptr()), 0);
            let w = CString::new("C4T").unwrap();
            assert_eq!(scrabble_word_valid(e, w.as_ptr()), -1);
            let q = CString::new("CA?").unwrap();
            let out = scrabble_search_json(e, 0, q.as_ptr(), 10);
            let s = CStr::from_ptr(out).to_str().unwrap().to_string();
            scrabble_string_free(out);
            assert!(
                s.starts_with("{\"ok\":true") && s.contains("\"CAT\""),
                "{s}"
            );
            let out = scrabble_search_json(e, 9, q.as_ptr(), 10);
            let s = CStr::from_ptr(out).to_str().unwrap().to_string();
            scrabble_string_free(out);
            assert!(s.starts_with("{\"ok\":false"), "{s}");
            scrabble_engine_free(e);
        }
    }
}
