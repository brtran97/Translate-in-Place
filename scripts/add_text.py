import argparse
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


TEXT = "こんにちは！"
PROJECT_DIR = Path(__file__).resolve().parents[1]
DEV_DIR = PROJECT_DIR / "data" / "dev"


@dataclass(frozen=True)
class LetteringStyle:
    font_file: str
    font_px: int
    stroke_px: int
    fill: str
    stroke: str
    layout: str = "horizontal"
    angle: int = 0
    shadow_px: int = 0


STYLES = {
    "standard": LetteringStyle("YuGothB.ttc", 33, 1, "black", "black"),
    "vertical": LetteringStyle("meiryob.ttc", 30, 1, "black", "black", "vertical"),
    "action": LetteringStyle("msgothic.ttc", 35, 3, "black", "white", angle=12),
    "stacked": LetteringStyle("YuGothB.ttc", 48, 3, "white", "black", "stacked", angle=-6),
    "dramatic": LetteringStyle("yumindb.ttf", 34, 2, "black", "white", shadow_px=4),
}
SAMPLE_STYLES = {
    "005": "vertical",
    "006": "action",
    "007": "stacked",
    "008": "dramatic",
    "017": "stacked",
    "018": "vertical",
    "019": "action",
    "020": "dramatic",
    "021": "action",
    "022": "vertical",
    "023": "stacked",
    "024": "dramatic",
}


def render_lettering(page_size, style):
    scale = min(page_size) / 256
    font_path = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / style.font_file
    font = ImageFont.truetype(str(font_path), max(1, round(style.font_px * scale)))
    stroke_width = round(style.stroke_px * scale)
    shadow = round(style.shadow_px * scale)
    text = TEXT
    if style.layout == "vertical":
        text = "\n".join(TEXT)
    elif style.layout == "stacked":
        text = TEXT[:3] + "\n" + TEXT[3:]

    layer = Image.new("RGBA", (1, 1))
    options = dict(font=font, align="center", spacing=0, stroke_width=stroke_width)
    left, top, right, bottom = ImageDraw.Draw(layer).multiline_textbbox((0, 0), text, **options)
    left, top = math.floor(left), math.floor(top)
    right, bottom = math.ceil(right), math.ceil(bottom)
    layer = Image.new("RGBA", (right - left + shadow, bottom - top + shadow))
    draw = ImageDraw.Draw(layer)
    if shadow:
        draw.multiline_text((shadow - left, shadow - top), text, fill="black", stroke_fill="black", **options)
    draw.multiline_text((-left, -top), text, fill=style.fill, stroke_fill=style.stroke, **options)
    if style.angle:
        layer = layer.rotate(style.angle, resample=Image.Resampling.BICUBIC, expand=True)
    return layer.crop(layer.getchannel("A").getbbox())


def main():
    parser = argparse.ArgumentParser(description="Add Japanese text and generate a mask for one dev sample.")
    parser.add_argument("sample_id", nargs="?", default="001", help="Three-digit sample ID (default: 001)")
    parser.add_argument("--style", choices=STYLES, help="Override the sample's default lettering style")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]{3}", args.sample_id):
        parser.error("sample_id must be three digits, for example 002")

    sample_name = f"{args.sample_id}.png"
    clean_path = DEV_DIR / "clean" / sample_name
    if not clean_path.is_file():
        raise SystemExit(f"Missing input image: {clean_path}")

    with Image.open(clean_path) as clean:
        page = clean.convert("RGB")

    style_name = args.style or SAMPLE_STYLES.get(args.sample_id, "standard")
    lettering = render_lettering(page.size, STYLES[style_name])
    position = ((page.width - lettering.width) // 2, (page.height - lettering.height) // 2)
    alpha = lettering.getchannel("A")
    text_alpha = Image.new("L", page.size, 0)
    text_alpha.paste(alpha, position)
    page.paste(lettering, position, alpha)
    mask = text_alpha.point(lambda opacity: 255 if opacity else 0)

    input_path = DEV_DIR / "input" / sample_name
    mask_path = DEV_DIR / "mask" / sample_name
    input_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    page.save(input_path)
    mask.save(mask_path)


if __name__ == "__main__":
    main()
