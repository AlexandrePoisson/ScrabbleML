"""Generate the Python reference that the Rust OCR (scrabble_ocr) must match.

Run from the repository root (needs opencv-python-headless, pillow, numpy,
onnxruntime; torch is not needed because export_onnx already checked that
ONNX Runtime and PyTorch agree on every labelled crop)::

    python mobile/rust/scrabble_ocr/tools/make_reference.py

OpenCV's x86-64 wheels hand ``warpPerspective`` (8UC3, linear) and the
cubic ``resize`` to Intel IPP, a closed library whose results differ by
one grey level on a few pixels. The exact fixtures are therefore made with
``cv2.ipp.setUseIPP(False)``, i.e. OpenCV's own portable code (what OpenCV
also runs on ARM); the predictions with IPP are recorded too
(``pred_ipp``) to measure the difference with the desktop web app.

It mirrors the web app flow (``/api/warp`` then ``/api/extract`` with the
CNN engine) with one change asked for the phone: the photo is first reduced
so that its longest side is at most 1500 px (``cv2.INTER_AREA``).

Outputs in ``mobile/rust/scrabble_ocr/fixtures/``:

* ``crops_reference.json``: for each of the 882 labelled crops, the FNV-1a
  hash of the 32x32 classifier input and the predicted label/probability.
* ``boards_reference.json``: for a set of corner choices on
  ``pictures/IMG_5002.jpeg``: the corners, the warped size, the hash of
  every 32x32 classifier input and the 15x15 predictions.
* ``IMG_5002_1500.png``: the photo as decoded by OpenCV and reduced to
  1500 px, so the Rust test starts from exactly the same pixels.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2  # type: ignore
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from scrabble import ocr  # noqa: E402

FIX = Path(__file__).resolve().parents[1] / "fixtures"
MODEL = ROOT / "mobile/assets/models/cnn_ocr.onnx"
MAX_SIDE = 1500
INNER_MARGIN = 0.18
ALPHABET = json.loads((ROOT / "mobile/assets/models/cnn_ocr.json").read_text())["alphabet"]


def fnv1a64(data: bytes) -> str:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def to_input(arr: np.ndarray) -> np.ndarray:
    """cnn_ocr.tensor_from_array without torch: PIL grayscale + bilinear resize."""
    if arr.ndim == 3:
        img = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    else:
        img = Image.fromarray(arr)
    img = img.convert("L").resize((32, 32), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def classify(sess: ort.InferenceSession, inputs: list[np.ndarray]) -> tuple[list[str], list[float]]:
    x = np.stack(inputs).astype(np.float32)[:, None, :, :] / 255.0
    x = (x - 0.5) / 0.5
    logits = sess.run(["logits"], {"input": x.astype(np.float32)})[0]
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    p = e / e.sum(axis=1, keepdims=True)
    idx = p.argmax(axis=1)
    return [ALPHABET[i] for i in idx], [float(p[k, i]) for k, i in enumerate(idx)]


def crops(sess: ort.InferenceSession) -> None:
    out = []
    for line in (ROOT / "webdata/cnn_manifest_flat.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        name = Path(rec["path"]).name
        p = ROOT / "webdata/cnn_images_flat" / name
        # Same reading as export_onnx.verify: RGB -> BGR like cv2.imread.
        bgr = np.ascontiguousarray(np.array(Image.open(p).convert("RGB"))[:, :, ::-1])
        out.append({"file": name, "label": rec["label"], "input": to_input(bgr)})
    labels, probs = classify(sess, [o["input"] for o in out])
    rows = [
        {"file": o["file"], "label": o["label"], "input_fnv": fnv1a64(o["input"].tobytes()), "pred": l, "prob": round(pr, 6)}
        for o, l, pr in zip(out, labels, probs)
    ]
    (FIX / "crops_reference.json").write_text(json.dumps(rows, indent=0) + "\n")
    acc = np.mean([r["pred"] == r["label"] for r in rows])
    print(f"crops: {len(rows)} samples, accuracy vs labels {acc:.4f}")


def warp(src: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Exactly webapp /api/warp."""
    rect = ocr._order_points(corners.astype(np.float32))
    (tl, tr, br, bl) = rect
    max_w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    max_h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array([[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]], dtype="float32")
    m = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(src, m, (max_w, max_h))
    side = max(max_w, max_h)
    return cv2.resize(warped, (side, side), interpolation=cv2.INTER_AREA)


def board(sess: ort.InferenceSession, src: np.ndarray, corners: np.ndarray, name: str, debug: Path | None) -> dict:
    cv2.ipp.setUseIPP(True)
    ipp = board_exact(sess, src, corners, name, None)
    cv2.ipp.setUseIPP(False)
    out = board_exact(sess, src, corners, name, debug)
    out["pred_ipp"] = ipp["pred"]
    return out


def board_exact(sess: ort.InferenceSession, src: np.ndarray, corners: np.ndarray, name: str, debug: Path | None) -> dict:
    warped = warp(src, corners)
    cells = ocr._slice_board_grid(warped, 15, inner_margin=INNER_MARGIN)
    inputs, cell_shapes = [], []
    for row in cells:
        for cell in row:
            proc = ocr._prep_cell_image(cell)
            cell_shapes.append(list(proc.shape))
            inputs.append(to_input(proc))
    labels, probs = classify(sess, inputs)
    if debug is not None:
        debug.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug / f"{name}_warped.png"), warped)
        np.save(debug / f"{name}_inputs.npy", np.stack(inputs))
    rows = ["".join(labels[r * 15:(r + 1) * 15]) for r in range(15)]
    return {
        "name": name,
        "corners": [[float(x), float(y)] for x, y in corners],
        "warped_side": int(warped.shape[0]),
        "warped_fnv": fnv1a64(warped.tobytes()),
        "input_fnv": [fnv1a64(i.tobytes()) for i in inputs],
        "pred": rows,
        "prob": [round(p, 6) for p in probs],
    }


def boards(sess: ort.InferenceSession, debug: Path | None) -> None:
    img = cv2.imread(str(ROOT / "pictures/IMG_5002.jpeg"))
    h, w = img.shape[:2]
    s = MAX_SIDE / float(max(h, w))
    img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(FIX / "IMG_5002_1500.png"), img)
    # Automatic detection (ocr.preprocess_board_image) fails on this photo, so
    # the corners of the 15x15 grid were placed by hand on the 1500 px image
    # (TL, TR, BR, BL), as the user does in the app.
    auto = np.array([[91, 300], [821, 301], [842, 1044], [59, 1039]], dtype=np.float64)
    rng = np.random.default_rng(20261129)
    variants = [("manual", auto)]
    # Corners as a user would drag them: a few pixels off, in any order.
    for k in range(7):
        jitter = rng.uniform(-6, 6, size=(4, 2))
        c = auto + jitter
        if k % 2:
            c = c[[2, 0, 3, 1]]
        variants.append((f"jitter{k}", np.round(c, 2)))
    out = [board(sess, img, c, n, debug) for n, c in variants]
    for b in out:
        n_ipp = sum(a != c for r, q in zip(b["pred"], b["pred_ipp"]) for a, c in zip(r, q))
        print(b["name"], b["warped_side"], "cells that change with IPP:", n_ipp)
        if b["name"] == "manual":
            print("\n".join(b["pred"]))
    (FIX / "boards_reference.json").write_text(json.dumps(out, indent=1) + "\n")


def main() -> None:
    FIX.mkdir(parents=True, exist_ok=True)
    cv2.ipp.setUseIPP(False)
    debug = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    crops(sess)
    boards(sess, debug)


if __name__ == "__main__":
    main()
