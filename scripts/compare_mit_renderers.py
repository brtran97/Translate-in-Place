"""Compare the installed MIT renderers on the archived balloon_dream baseline."""

import argparse
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
MIT = ROOT / "third_party" / "manga-image-translator"
BASELINE = ROOT / "outputs" / "mit_balloon_dream"
OUTPUT = ROOT / "outputs" / "mit_balloon_dream_renderers"
RENDERERS = ("default", "manga2eng", "manga2eng_pillow")
PREVIEW_IDS = {"004", "006", "007", "009", "012"}

sys.path.insert(0, str(MIT))
from manga_translator.config import Config, Renderer
from manga_translator.manga_translator import MangaTranslator
from manga_translator.rendering import text_render
from manga_translator.utils import Context, init_logging


def archived_regions(path):
    record = path.read_text(encoding="utf-8")
    blocks = re.split(r"^-- \d+ --\s*$", record, flags=re.MULTILINE)[1:]
    regions = []
    for block in blocks:
        text = re.search(r"^text: +(.*?)^trans: +(.*?)^coords:", block, re.MULTILINE | re.DOTALL)
        if text is None:
            raise ValueError(f"Malformed text region in {path}")
        polygons = []
        for coords in re.findall(r"^coords: \[(.*)\]$", block, flags=re.MULTILINE):
            values = re.sub(r"np\.int(?:32|64)\((-?\d+)\)", r"\1", coords)
            polygons.append([int(value) for value in values.split(",")])
        regions.append((text[1].strip(), text[2].strip(), polygons))
    return regions


def image_array(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


class RendererComparison(MangaTranslator):
    async def render_page(self, page, config):
        self.page = page
        self.rendered = {}
        with Image.open(ROOT / page["source"]) as source:
            await self.translate(source, config, skip_context_save=True)
        if set(self.rendered) != set(RENDERERS):
            raise RuntimeError("MIT exited before rendering a page with archived text")
        return self.rendered

    async def _run_inpainting(self, config, ctx):
        return image_array(BASELINE / self.page["intermediates"]["inpainted.png"])

    async def _run_text_rendering(self, config, ctx):
        # Recover the live OCR geometry, then use the exact archived English strings.
        archived = archived_regions(BASELINE / self.page["text"])
        if len(archived) != len(ctx.text_regions):
            raise ValueError(f"Archived and current region counts differ on page {self.page['page']}")
        for region, (original, translation, polygons) in zip(ctx.text_regions, archived, strict=True):
            current_coords = [line.ravel().tolist() for line in region.lines]
            if region.text.strip() != original or current_coords != polygons:
                raise ValueError(f"Archived OCR text or coordinates differ on page {self.page['page']}")
            region.translation = translation

        for name in RENDERERS:
            # The upstream glyph cache key does not include the selected font.
            text_render.get_char_glyph.cache_clear()
            settings = config.model_copy(deep=True)
            settings.render.renderer = Renderer(name)
            # The renderers can move or resize regions and draw into the canvas.
            render_ctx = Context(**ctx)
            render_ctx.img_inpainted = ctx.img_inpainted.copy()
            render_ctx.img_rgb = ctx.img_rgb.copy()
            render_ctx.text_regions = deepcopy(ctx.text_regions)
            self.rendered[name] = await self.render_variant(name, settings, render_ctx)
        return self.rendered["default"]

    async def render_variant(self, name, config, ctx):
        return await super()._run_text_rendering(config, ctx)


def save_preview(page_id, images, path):
    width, height = images["default"].size
    preview = Image.new("RGB", (width * len(images), height + 34), "white")
    labels = ImageDraw.Draw(preview)
    for index, (name, image) in enumerate(images.items()):
        x = index * width
        labels.text((x + 10, 10), f"{page_id}  {name}", fill="black")
        preview.paste(image, (x, 34))
    preview.save(path)


async def run(selected):
    init_logging()
    baseline = json.loads((BASELINE / "run_summary.json").read_text(encoding="utf-8"))
    commit = subprocess.check_output(["git", "-C", str(MIT), "rev-parse", "HEAD"], text=True).strip()
    if commit != baseline["mit_commit"]:
        raise ValueError("Installed MIT commit differs from the archived baseline")
    config = Config.model_validate_json((BASELINE / "config.json").read_bytes())
    engine = RendererComparison({"use_gpu_limited": True, "kernel_size": 3, "font_path": ""})
    for name in (*RENDERERS, "previews"):
        (OUTPUT / name).mkdir(parents=True, exist_ok=True)
    records = []
    for page in baseline["pages"]:
        page_id = page["page"]
        if selected and page_id not in selected:
            continue
        archived_default = image_array(BASELINE / page["image"])
        if page["status"] == "no_translated_text":
            renders = dict.fromkeys(RENDERERS, archived_default)
        else:
            renders = await engine.render_page(page, config.model_copy(deep=True))
        images = {name: Image.fromarray(render) for name, render in renders.items()}
        paths = {}
        for name, image in images.items():
            path = OUTPUT / name / f"balloon_dream_{page_id}.png"
            image.save(path)
            paths[name] = path.relative_to(OUTPUT).as_posix()
        record = {
            "page": page_id,
            "text_regions": page["text_regions_with_translation"],
            "default_matches_archived_png_pixels": np.array_equal(renders["default"], archived_default),
            "images": paths,
        }
        if page_id in PREVIEW_IDS:
            preview = OUTPUT / "previews" / f"{page_id}.png"
            save_preview(page_id, images, preview)
            record["preview"] = preview.relative_to(OUTPUT).as_posix()
        records.append(record)
        print(f"{page_id}: rendered all modes, archived default match={record['default_matches_archived_png_pixels']}", flush=True)
    report = {"mit_commit": commit, "configuration": baseline["configuration"], "pages": records}
    name = "smoke_summary.json" if selected else "run_summary.json"
    (OUTPUT / name).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", nargs="+", choices=[f"{i:03d}" for i in range(38)])
    asyncio.run(run(parser.parse_args().pages))
