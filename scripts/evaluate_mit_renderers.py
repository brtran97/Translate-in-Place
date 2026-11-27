"""Measure MIT's rendered line breaks and letter sizes and prepare layout review sheets."""

import argparse
import asyncio
from contextlib import ExitStack
import json
import re
import subprocess
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from compare_mit_renderers import BASELINE, MIT, OUTPUT, RENDERERS, ROOT
from compare_mit_renderers import RendererComparison, archived_regions, image_array
from manga_translator import rendering
from manga_translator.config import Config
from manga_translator.rendering import text_render, text_render_eng, text_render_pillow_eng


EVAL = OUTPUT / "evaluation"
LETTER_HEIGHT_THRESHOLD = 9
REFERENCE_WIDTH = 768


def glyph_box(alpha, x=0, y=0, shape=None):
    if shape is not None:
        height, width = shape[:2]
        left, top = max(0, x), max(0, y)
        right, bottom = min(width, x + alpha.shape[1]), min(height, y + alpha.shape[0])
        if right <= left or bottom <= top:
            return None
        alpha = alpha[top-y:bottom-y, left-x:right-x]
        x, y = left, top
    gx, gy, gw, gh = cv2.boundingRect((alpha >= 128).astype(np.uint8))
    return [x + gx, y + gy, x + gx + gw, y + gy + gh] if gw and gh else None


class RenderTrace:
    """Observe the pinned renderers in memory without changing their drawing operations."""

    def __init__(self, shape):
        self.shape = shape
        self.records = []

    def installed(self, name):
        hooks = ExitStack()
        if name == "default":
            hooks.enter_context(patch.object(rendering, "render", self.default_region))
            hooks.enter_context(patch.object(text_render, "calc_horizontal", self.default_lines))
            hooks.enter_context(patch.object(cv2, "warpPerspective", self.default_placement))
        elif name == "manga2eng":
            hooks.enter_context(patch.object(text_render_eng, "render_lines", self.english_lines))
            hooks.enter_context(patch.object(Image.Image, "paste", self.paste_hook()))
        else:
            hooks.enter_context(patch.object(ImageDraw.ImageDraw, "multiline_text", self.pillow_hook()))
            hooks.enter_context(patch.object(Image.Image, "paste", self.paste_hook()))
        return hooks

    def default_region(self, *args, **kwargs):
        self.records.append({})
        return DRAW_DEFAULT(*args, **kwargs)

    def default_lines(self, font_size, content, *args, **kwargs):
        result = DEFAULT_LINES(font_size, content, *args, **kwargs)
        # The same function is also used for sizing estimates before rendering.
        # At draw time the call occurs between render() and warpPerspective().
        if self.records and not self.records[-1]:
            self.records[-1].update(lines=result[0], cap_px=cap_height(font_size))
        return result

    def default_placement(self, source, transform, size, *args, **kwargs):
        result = WARP(source, transform, size, *args, **kwargs)
        record = self.records[-1]
        if "cap_px" not in record:
            raise ValueError("Expected the default renderer to draw horizontal English")
        height, width = source.shape[:2]
        points = np.array([[[width / 2, height / 2], [width / 2, height / 2 + record["cap_px"]]]])
        projected = cv2.perspectiveTransform(points, transform)[0]
        record["cap_px"] = float(np.linalg.norm(projected[1] - projected[0]))
        record["glyph_xyxy"] = glyph_box(result[:, :, 3])
        return result

    def english_lines(self, textlines, canvas_h, canvas_w, font_size, *args, **kwargs):
        self.records.append({"lines": [line.text for line in textlines], "cap_px": cap_height(font_size)})
        return ENGLISH_LINES(textlines, canvas_h, canvas_w, font_size, *args, **kwargs)

    def pillow_hook(self):
        def multiline_text(draw, xy, content, *args, font, **kwargs):
            top, bottom = font.getbbox("H")[1::2]
            self.records.append({"lines": content.split("\n"), "cap_px": bottom - top})
            return PILLOW_LINES(draw, xy, content, *args, font=font, **kwargs)
        return multiline_text

    def paste_hook(self):
        def paste(image, layer, box=None, mask=None):
            if image.size == self.shape[1::-1] and image.mode == "RGB" and mask is layer and layer.mode == "RGBA":
                index = sum("glyph_xyxy" in record for record in self.records)
                self.records[index]["glyph_xyxy"] = glyph_box(np.asarray(layer)[:, :, 3], *box, self.shape)
            return PASTE(image, layer, box, mask)
        return paste


DRAW_DEFAULT = rendering.render
DEFAULT_LINES = text_render.calc_horizontal
WARP = cv2.warpPerspective
ENGLISH_LINES = text_render_eng.render_lines
PILLOW_LINES = ImageDraw.ImageDraw.multiline_text
PASTE = Image.Image.paste


def cap_height(font_size):
    return text_render.get_char_glyph("H", font_size, 0).bitmap.rows


def split_words(translation, lines):
    # A renderer may add a hyphen and may normalize whitespace and punctuation.
    # Map wrap points through the alphabetic characters back to the original.
    words = list(re.finditer(r"[A-Za-z]+(?:['’][A-Za-z]+)*", translation))
    source = "".join("".join(re.findall("[A-Za-z]", word[0])).lower() for word in words)
    printed = ["".join(re.findall("[A-Za-z]", line)).lower() for line in lines]
    if "".join(printed) != source:
        raise ValueError(f"Unexpected letter change in {translation!r} -> {lines!r}")
    breaks = set(np.cumsum([len(line) for line in printed[:-1]]).tolist())
    splits = []
    offset = 0
    for word in words:
        length = len(re.findall("[A-Za-z]", word[0]))
        if any(offset < boundary < offset + length for boundary in breaks):
            splits.append(word[0])
        offset += length
    return splits


class EvaluationComparison(RendererComparison):
    async def render_variant(self, name, config, ctx):
        trace = RenderTrace(ctx.img_rgb.shape)
        with trace.installed(name):
            output = await super().render_variant(name, config, ctx)
        if len(trace.records) != len(ctx.text_regions):
            raise ValueError(f"Missing {name} render records on page {self.page['page']}")
        for record, region in zip(trace.records, ctx.text_regions, strict=True):
            if record["glyph_xyxy"] is None:
                raise ValueError(f"No glyphs on canvas for page {self.page['page']}: {region.translation!r}")
            record["split_words"] = split_words(region.translation, record["lines"])
            record["cap_px_at_768"] = round(record.pop("cap_px") * REFERENCE_WIDTH / output.shape[1], 2)
            record["small_type"] = record["cap_px_at_768"] < LETTER_HEIGHT_THRESHOLD
        self.traces[name] = trace.records
        return output


def region_box(polygons):
    coords = np.array(polygons).reshape(-1, 2)
    return [*coords.min(axis=0).tolist(), *coords.max(axis=0).tolist()]


def review_sheet(page_id, panels, records, path):
    width = 420
    height = round(panels["source"].height * width / panels["source"].width)
    sheet = Image.new("RGB", (len(panels) * (width + 4), height + 26), "#ebedf0")
    header = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=13)
    for column, (name, canvas) in enumerate(panels.items()):
        image = canvas.resize((width, height), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(image)
        ratio = width / canvas.width
        for record in records:
            box = record["source_xyxy"] if name == "source" else record["renderers"][name]["glyph_xyxy"]
            x1, y1, x2, y2 = [round(v * ratio) for v in box]
            label = str(record["id"])
            label_x = max(1, x1 - 10)
            label_y = max(1, y1 - 12)
            draw.text((label_x, label_y), label, font=font, fill="#d00050", stroke_width=1, stroke_fill="white")
        start = column * (width + 4)
        header.text((start + 5, 5), f"{page_id}   {name}", font=font, fill="#282c30")
        sheet.paste(image, (start, 26))
    sheet.save(path)


async def run(selected):
    baseline = json.loads((BASELINE / "run_summary.json").read_text(encoding="utf-8"))
    comparison = json.loads((OUTPUT / "run_summary.json").read_text(encoding="utf-8"))
    commit = subprocess.check_output(["git", "-C", str(MIT), "rev-parse", "HEAD"], text=True).strip()
    if commit != baseline["mit_commit"] or commit != comparison["mit_commit"]:
        raise ValueError("Installed MIT version differs from the archived comparisons")
    config = Config.model_validate_json((BASELINE / "config.json").read_bytes())
    engine = EvaluationComparison({"use_gpu_limited": True, "kernel_size": 3, "font_path": ""})
    (EVAL / "review").mkdir(parents=True, exist_ok=True)
    pages = {}
    filename = "pilot_trace.json" if selected else "trace.json"
    result = {"mit_commit": commit, "small_type_threshold": LETTER_HEIGHT_THRESHOLD, "pages": pages}
    for page, previous in zip(baseline["pages"], comparison["pages"], strict=True):
        page_id = page["page"]
        if page_id != previous["page"]:
            raise ValueError("Baseline and comparison pages are in different orders")
        if not previous["text_regions"] or (selected and page_id not in selected):
            continue
        engine.traces = {}
        rendered = await engine.render_page(page, config.model_copy(deep=True))
        for name, image in rendered.items():
            if not np.array_equal(image, image_array(OUTPUT / previous["images"][name])):
                raise ValueError(f"Replayed rendering differs from saved result: {page_id}/{name}")
        regions = archived_regions(BASELINE / page["text"])
        if len(regions) != previous["text_regions"]:
            raise ValueError(f"Wrong number of text regions on page {page_id}")
        records = [
            {
                "id": index + 1,
                "translation": translation,
                "source_xyxy": region_box(polygons),
                "renderers": {name: engine.traces[name][index] for name in RENDERERS},
            }
            for index, (_, translation, polygons) in enumerate(regions)
        ]
        panels = {"source": Image.fromarray(image_array(ROOT / page["source"]))}
        panels.update({name: Image.fromarray(image) for name, image in rendered.items()})
        review_sheet(page_id, panels, records, EVAL / "review" / f"{page_id}.png")
        pages[page_id] = records
        (EVAL / filename).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{page_id}: verified all three images, traced {len(records)} text regions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", nargs="+")
    asyncio.run(run(parser.parse_args().pages))
