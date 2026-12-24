"""Render the launcher icons of Android and iOS from the SVG files next to this script.

    pip install cairosvg pillow
    python tool/icon/make_icons.py        (from mobile/app)

The drawings are 108 x 108 like Android's adaptive icons: launchers show the
72 x 72 centre, cut to their own shape.
"""

import io
import json
from pathlib import Path

import cairosvg
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
APP = HERE.parent.parent
RES = APP / "android/app/src/main/res"
IOS = APP / "ios/Runner/Assets.xcassets/AppIcon.appiconset"
DENSITIES = {"mdpi": 1, "hdpi": 1.5, "xhdpi": 2, "xxhdpi": 3, "xxxhdpi": 4}


def render(name: str, size: int) -> Image.Image:
    png = cairosvg.svg2png(url=str(HERE / f"{name}.svg"), output_width=size, output_height=size)
    return Image.open(io.BytesIO(png)).convert("RGBA")


def main() -> None:
    # The part launchers show, 1024 px wide.
    full = Image.alpha_composite(render("background", 1536), render("foreground", 1536)).crop((256, 256, 1280, 1280))

    rounded = Image.new("L", full.size)
    ImageDraw.Draw(rounded).rounded_rectangle((0, 0, 1023, 1023), 220, fill=255)
    legacy = full.copy()
    legacy.putalpha(rounded)

    for density, k in DENSITIES.items():
        folder = RES / f"mipmap-{density}"
        folder.mkdir(exist_ok=True)
        # Before Android 8, then the layers of the adaptive icon.
        legacy.resize((round(48 * k),) * 2, Image.LANCZOS).save(folder / "ic_launcher.png")
        for layer in ("background", "foreground", "monochrome"):
            render(layer, round(108 * k)).save(folder / f"ic_launcher_{layer}.png")

    for image in json.loads((IOS / "Contents.json").read_text())["images"]:
        side = round(float(image["size"].split("x")[0]) * int(image["scale"][0]))
        # iOS refuses transparency and rounds the corners itself.
        full.convert("RGB").resize((side, side), Image.LANCZOS).save(IOS / image["filename"])


if __name__ == "__main__":
    main()
