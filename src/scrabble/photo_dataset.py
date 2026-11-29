"""Labelled cells from whole-board photos (pictures/labels.json).

For each photo: warp the grid (same steps as the web app and the phone),
turn the board upright (the quarter turn whose empty/occupied pattern best
matches the label grid), cut the 225 cells, prepare them like
ocr._prep_cell_image and write them as PNG with a JSONL manifest that
cnn_ocr.py can train on.

    python -m scrabble.photo_dataset --out webdata/cnn_images_photos

Samples saved by the app's debug mode (exported zip, unzipped) are added
with --samples DIR: every DIR/*/label.json with its photo (photo.png).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2  # type: ignore
import numpy as np

from scrabble import ocr

ROOT = Path(__file__).resolve().parents[2]
INNER_MARGIN = 0.18


def warp(src: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Same as webapp /api/warp."""
    rect = ocr._order_points(corners.astype(np.float32))
    (tl, tr, br, bl) = rect
    max_w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    max_h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array([[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]], dtype="float32")
    m = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(src, m, (max_w, max_h))
    side = max(max_w, max_h)
    return cv2.resize(warped, (side, side), interpolation=cv2.INTER_AREA)


def occupied(cell_bgr: np.ndarray) -> bool:
    """A tile: mostly light and unsaturated (the board squares are coloured)."""
    hsv = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2HSV)
    light = (hsv[..., 2] > 140) & (hsv[..., 1] < 100)
    return light.mean() > 0.4


def upright(warped: np.ndarray, grid: list[str]) -> tuple[np.ndarray, int, float]:
    want = np.array([[ch != '.' for ch in row] for row in grid])
    best = None
    for k in range(4):
        w = np.ascontiguousarray(np.rot90(warped, k))
        cells = ocr._slice_board_grid(w, 15, inner_margin=INNER_MARGIN)
        got = np.array([[occupied(c) for c in row] for row in cells])
        agree = float((got == want).mean())
        if best is None or agree > best[2]:
            best = (w, k, agree)
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default=str(ROOT / "pictures/labels.json"))
    ap.add_argument("--out", default=str(ROOT / "webdata/cnn_images_photos"))
    ap.add_argument("--samples", action="append", default=[], help="folder of samples exported by the app")
    args = ap.parse_args()
    labels = json.loads(Path(args.labels).read_text())
    for folder in args.samples:
        for lab in sorted(Path(folder).glob("*/label.json")):
            d = json.loads(lab.read_text())
            game = f"app_{lab.parent.name}"
            labels["games"][game] = d["board"]
            labels["photos"].append({"file": str(lab.parent / d["photo"]), "game": game, "corners": d["corners"]})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for photo in labels["photos"]:
        grid = labels["games"][photo["game"]]
        src = cv2.imread(str(Path(args.labels).parent / photo["file"]))
        corners = np.array(photo["corners"], dtype=np.float32).reshape(4, 2)
        w, k, agree = upright(warp(src, corners), grid)
        print(f"{photo['file']}: {k} quarter turn(s), occupancy agreement {agree:.3f}")
        if agree < 0.97:
            print("  skipped: corners or labels do not match")
            continue
        cells = ocr._slice_board_grid(w, 15, inner_margin=INNER_MARGIN)
        stem = Path(photo["file"]).parent.name + "_" + Path(photo["file"]).stem if "/" in photo["file"] else Path(photo["file"]).stem
        for r, row in enumerate(cells):
            for c, cell in enumerate(row):
                label = grid[r][c]
                name = f"{stem}_{r:02d}_{c:02d}.png"
                cv2.imwrite(str(out / name), ocr._prep_cell_image(cell))
                manifest.append({"path": name, "label": label, "row": r, "col": c, "photo": photo["file"]})
    with (out / "manifest.jsonl").open("w") as f:
        for m in manifest:
            f.write(json.dumps(m) + "\n")
    print(f"{len(manifest)} cells in {out}")


if __name__ == "__main__":
    main()
