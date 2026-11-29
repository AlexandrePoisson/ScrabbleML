//! The C ABI end to end (needs ORT_DYLIB_PATH, skipped otherwise).
#![cfg(feature = "onnx")]

use std::ffi::{CStr, CString};
use std::path::Path;

use scrabble_ocr::ffi::*;

#[test]
fn read_board_through_ffi() {
    if std::env::var_os("ORT_DYLIB_PATH").is_none() {
        eprintln!("ORT_DYLIB_PATH not set: skipping");
        return;
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let model = std::fs::read(root.join("mobile/assets/models/cnn_ocr.onnx")).unwrap();
    let info = CString::new(
        std::fs::read_to_string(root.join("mobile/assets/models/cnn_ocr.json")).unwrap(),
    )
    .unwrap();
    let jpeg = std::fs::read(root.join("pictures/IMG_5002.jpeg")).unwrap();
    // Corners of the grid in the 1134x2016 photo, in a scrambled order.
    let corners = [1131.6, 1403.1, 122.3, 403.2, 79.3, 1396.4, 1103.4, 404.5];
    unsafe {
        let ocr = scrabble_ocr_new(model.as_ptr(), model.len(), info.as_ptr(), std::ptr::null());
        assert!(!ocr.is_null());
        let out =
            scrabble_ocr_read_encoded(ocr, jpeg.as_ptr(), jpeg.len(), corners.as_ptr(), 0, 0.0);
        let json = CStr::from_ptr(out).to_str().unwrap().to_owned();
        scrabble_ocr_string_free(out);
        assert!(json.starts_with("{\"ok\":true"), "{json}");
        assert!(json.contains("\"BERLIN?..A.....\""), "{json}");

        let bad = [0.0; 8];
        let out = scrabble_ocr_read_encoded(ocr, jpeg.as_ptr(), jpeg.len(), bad.as_ptr(), 0, 0.0);
        let json = CStr::from_ptr(out).to_str().unwrap().to_owned();
        scrabble_ocr_string_free(out);
        assert!(json.starts_with("{\"ok\":false"), "{json}");

        // Raw RGBA pixels (what Flutter's Image.toByteData gives).
        let rgb = image::load_from_memory(&jpeg).unwrap().to_rgba8();
        let (w, h) = rgb.dimensions();
        let out =
            scrabble_ocr_read_pixels(ocr, rgb.as_ptr(), w, h, w * 4, 4, corners.as_ptr(), 0, 0.0);
        let json2 = CStr::from_ptr(out).to_str().unwrap().to_owned();
        scrabble_ocr_string_free(out);
        assert!(json2.contains("\"BERLIN?..A.....\""), "{json2}");

        // With the dictionary: the network's reading is kept in "read".
        let dawg = std::fs::read(root.join("mobile/app/assets/fr_ods8.dawg")).unwrap();
        assert!(scrabble_ocr_set_dictionary(ocr, dawg.as_ptr(), dawg.len()));
        assert!(!scrabble_ocr_set_dictionary(ocr, b"nope".as_ptr(), 4));
        let out =
            scrabble_ocr_read_encoded(ocr, jpeg.as_ptr(), jpeg.len(), corners.as_ptr(), 0, 0.0);
        let json3 = CStr::from_ptr(out).to_str().unwrap().to_owned();
        scrabble_ocr_string_free(out);
        let v: serde_json::Value = serde_json::from_str(&json3).unwrap();
        assert_eq!(v["read"][8], "BERLIN?..A.....", "{json3}");
        assert_eq!(v["alts"].as_array().unwrap().len(), 225);
        assert!(v["fixed"].is_array() && v["doubtful"].is_array());
        scrabble_ocr_free(ocr);
    }
}
