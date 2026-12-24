"""Labelled cells from whole-board photos (pictures/labels.json).

For each photo: warp the grid (same steps as the web app and the phone),
turn the board upright (the quarter turn whose empty/occupied pattern best
matches the label grid), cut the 225 cells, prepare them like
ocr._prep_cell_image and write them as PNG with a JSONL manifest that
cnn_ocr.py can train on.

    python -m scrabble.photo_dataset --out webdata/cnn_images_photos

Samples saved by the app's debug mode (exported zip, unzipped) are added
with --samples DIR: every DIR/*/label.json with its photo. Views of the
shooting mode that were not checked in the app have no label.json and are left
out.

--jitter N adds N crops of every tile, each moved at random by up to 15 % of a
square: tiles are not laid exactly in the middle of their square.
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
MAX_SHIFT = 0.15
# Same values as the phone (OcrOptions::tile_height, pipeline::FOCAL).
TILE_HEIGHT = 0.25
FOCAL = 0.75


def clockwise(corners: np.ndarray) -> np.ndarray:
    """The 4 corners clockwise on screen, from the one with the smallest x + y."""
    centre = corners.mean(axis=0)
    q = corners[np.argsort(np.arctan2(*(corners - centre).T[::-1]))]
    return np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)


def lift(corners: np.ndarray, width: int, height: int) -> np.ndarray:
    """Corners in the plane of the tiles' faces (pipeline::lift_corners in the
    Rust crate): seen at an angle, letters stand away from their square."""
    f = FOCAL * max(width, height)
    centre = np.array([width / 2, height / 2])
    grid = np.array([[0, 0], [15, 0], [15, 15], [0, 15]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(grid, ((corners - centre) / f).astype(np.float32))
    u, v, t = m.T
    up = np.cross(u, v)
    up *= TILE_HEIGHT * np.sqrt(np.linalg.norm(u) * np.linalg.norm(v)) / np.linalg.norm(up)
    if up @ t > 0:  # towards the camera, at the origin
        up = -up
    p = grid @ np.stack([u, v]) + t + up
    return centre + f * p[:, :2] / p[:, 2:]


def warp(src: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Same as webapp /api/warp, in the plane of the tiles' faces."""
    rect = lift(clockwise(corners), src.shape[1], src.shape[0]).astype(np.float32)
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


def shifted_cell(board: np.ndarray, r: int, c: int, dx: float, dy: float) -> np.ndarray:
    """Square (r, c) cut like ocr._slice_board_grid, moved by (dx, dy) squares."""
    step = board.shape[0] / 15
    x0, y0 = (c + dx + INNER_MARGIN) * step, (r + dy + INNER_MARGIN) * step
    side = int(round((1 - 2 * INNER_MARGIN) * step))
    x0 = min(max(int(round(x0)), 0), board.shape[1] - side)
    y0 = min(max(int(round(y0)), 0), board.shape[0] - side)
    return board[y0:y0 + side, x0:x0 + side]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default=str(ROOT / "pictures/labels.json"))
    ap.add_argument("--out", default=str(ROOT / "webdata/cnn_images_photos"))
    ap.add_argument("--samples", action="append", default=[], help="folder of samples exported by the app")
    ap.add_argument("--jitter", type=int, default=0, help="extra shifted crops per tile")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    labels = json.loads(Path(args.labels).read_text())
    for folder in args.samples:
        for lab in sorted(Path(folder).glob("*/label.json")):
            d = json.loads(lab.read_text())
            game = f"app_{lab.parent.name}"
            labels["games"][game] = d["board"]
            labels["photos"].append({
                "file": str((lab.parent / d["photo"]).resolve()),
                "game": game,
                "corners": d["corners"],
                "width": d["width"],
                "hidden": d.get("hidden", []),
            })
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for photo in labels["photos"]:
        grid = labels["games"][photo["game"]]
        src = cv2.imread(str(Path(args.labels).parent / photo["file"]))
        corners = np.array(photo["corners"], dtype=np.float32).reshape(4, 2)
        # The app may give corners on a reduced copy of the photo it keeps.
        corners *= src.shape[1] / photo.get("width", src.shape[1])
        w, k, agree = upright(warp(src, corners), grid)
        print(f"{photo['file']}: {k} quarter turn(s), occupancy agreement {agree:.3f}")
        if agree < 0.97:
            print("  skipped: corners or labels do not match")
            continue
        cells = ocr._slice_board_grid(w, 15, inner_margin=INNER_MARGIN)
        stem = Path(photo["file"]).parent.name + "_" + Path(photo["file"]).stem if "/" in photo["file"] else Path(photo["file"]).stem
        for r, row in enumerate(cells):
            for c, cell in enumerate(row):
                if [r, c] in photo.get("hidden", []):
                    continue
                label = grid[r][c]
                name = f"{stem}_{r:02d}_{c:02d}.png"
                cv2.imwrite(str(out / name), ocr._prep_cell_image(cell))
                manifest.append({"path": name, "label": label, "row": r, "col": c, "photo": photo["file"]})
                for k in range(args.jitter if label != "." else 0):
                    dx, dy = rng.uniform(-MAX_SHIFT, MAX_SHIFT, 2)
                    name = f"{stem}_{r:02d}_{c:02d}_j{k}.png"
                    cv2.imwrite(str(out / name), ocr._prep_cell_image(shifted_cell(w, r, c, dx, dy)))
                    manifest.append({"path": name, "label": label, "row": r, "col": c, "photo": photo["file"]})
    with (out / "manifest.jsonl").open("w") as f:
        for m in manifest:
            f.write(json.dumps(m) + "\n")
    print(f"{len(manifest)} cells in {out}")


if __name__ == "__main__":
    main()
