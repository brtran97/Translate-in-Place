"""Score the team's sentence-level NLLB on annotated OpenMantra pages."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import transformers
import yaml
from huggingface_hub import snapshot_download
from sacrebleu.metrics import CHRF

from src.data.openmantra import load_openmantra
from src.pipeline.translate import NLLBTranslator, needs_translation


ROOT = Path(__file__).resolve().parents[1]


def markdown_cell(value: str) -> str:
    return " ".join(value.split()).replace("|", "\\|")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "openmantra")
    parser.add_argument("--book", required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--pages", nargs="+", help="Image filename stems, e.g. 004 006 012")
    selection.add_argument("--all-pages", action="store_true", help="All pages with aligned Japanese and English")
    parser.add_argument("--revision", help="Hugging Face model commit or tag")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.pages and len(set(args.pages)) != len(args.pages):
        parser.error("--pages must contain distinct filename stems")
    book_pages = {
        Path(page.image_path).stem: page
        for page in load_openmantra(args.dataset)
        if page.book == args.book
    }
    if not book_pages:
        parser.error(f"Unknown OpenMantra book: {args.book!r}")
    page_ids = sorted(book_pages) if args.all_pages else args.pages
    if missing := sorted(set(page_ids) - book_pages.keys()):
        parser.error(f"Unknown images in {args.book!r}: {', '.join(missing)}")

    config = yaml.safe_load((ROOT / "configs" / "pipeline" / "baseline.yaml").read_text(encoding="utf-8"))
    options = dict(config["translator"])
    if options.pop("name") != "nllb":
        raise ValueError("Expected the team baseline to specify NLLB")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {options['model']} on {device}...", flush=True)
    snapshot = Path(snapshot_download(
        options["model"], revision=args.revision, ignore_patterns=[".gitattributes", "README.md"],
    ))
    translator = NLLBTranslator(device=device, **(options | {"model": str(snapshot)}))
    metric = CHRF()

    rows = []
    page_results = []
    pages_without_scorable_pairs = []
    for page_id in page_ids:
        page = book_pages[page_id]
        eligible = [
            (index, bubble)
            for index, bubble in enumerate(page.bubbles, start=1)
            if bubble.text_ja.strip() and bubble.text_en.strip()
        ]
        if not eligible:
            if not args.all_pages:
                raise ValueError(f"Page {page_id} has no annotated Japanese–English pairs")
            pages_without_scorable_pairs.append(page_id)
            print(f"Page {page_id}: skipped (no Japanese–English pairs)", flush=True)
            continue
        predictions = translator.translate([bubble.text_ja for _, bubble in eligible])
        references = [bubble.text_en for _, bubble in eligible]
        for (index, bubble), prediction in zip(eligible, predictions, strict=True):
            rows.append({
                "page": page_id,
                "annotation_page_index": page.index,
                "bubble_id": f"{args.book}/{page_id}/{index:02}",
                "bbox_xyxy": [bubble.xmin, bubble.ymin, bubble.xmax, bubble.ymax],
                "text_ja": bubble.text_ja,
                "reference_en": bubble.text_en,
                "prediction_en": prediction,
                "punctuation_passthrough": not needs_translation(bubble.text_ja),
            })
        page_results.append({
            "page": page_id,
            "annotated": len(page.bubbles),
            "scored": len(eligible),
            "chrf": metric.corpus_score(predictions, [references]).score,
        })
        print(f"Page {page_id}: {len(predictions)} predictions", flush=True)

    if not rows:
        raise ValueError(f"No scorable regions in {args.book!r}")
    corpus_score = metric.corpus_score(
        [row["prediction_en"] for row in rows],
        [[row["reference_en"] for row in rows]],
    )
    summary = {
        "book": args.book,
        "context_bubbles": 0,
        "model": options["model"],
        "model_revision": snapshot.name,
        "translator_config": options,
        "device": device,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "annotation_sha256": hashlib.sha256((args.dataset / "annotation.json").read_bytes()).hexdigest(),
        "pages": page_results,
        "scored": len(rows),
        "pages_without_scorable_pairs": pages_without_scorable_pairs,
        "skipped_empty_source_or_reference": sum(len(book_pages[page].bubbles) for page in page_ids) - len(rows),
        "punctuation_passthrough": sum(row["punctuation_passthrough"] for row in rows),
        "empty_predictions": sum(not row["prediction_en"].strip() for row in rows),
        "chrf": corpus_score.score,
        "metric_signature": str(metric.get_signature()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, content in (("summary.json", summary), ("predictions.json", rows)):
        (args.output / filename).write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    table = [
        "# OpenMantra NLLB translation baseline",
        "",
        f"`{args.book}` development pages · {len(rows)} scored regions · chrF **{corpus_score.score:.2f}**",
        "",
        "| Bubble | Japanese source | Human English | NLLB English |",
        "|---|---|---|---|",
    ]
    for row in rows:
        values = (row["bubble_id"], row["text_ja"], row["reference_en"], row["prediction_en"])
        table.append("| " + " | ".join(markdown_cell(value) for value in values) + " |")
    (args.output / "comparison.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print(f"chrF {corpus_score.score:.2f} over {len(rows)} regions", flush=True)


if __name__ == "__main__":
    main()
