"""Translate frozen OpenMantra targets or score archived predictions."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
from statistics import fmean
import subprocess
import sys
from tempfile import NamedTemporaryFile

from sacrebleu.metrics import CHRF

from src.data.openmantra import load_openmantra
from src.pipeline.translate import NLLBTranslator, needs_translation


ROOT = Path(__file__).resolve().parents[1]
MIT = ROOT / "third_party" / "manga-image-translator"
NLLB_REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
MIT_REVISION = "89d7a8ead7fc6f9b21236a6c51d3854ccfe0acbf"
COMET_MODEL = "Unbabel/wmt22-comet-da"
COMET_REVISION = "2760a223ac957f30acfb18c8aa649b01cf1d75f2"


def aligned_books(dataset: Path, designs: list[Path]) -> dict:
    pages = {(page.book, Path(page.image_path).stem): page for page in load_openmantra(dataset)}
    result = {}
    for path in designs:
        content = path.read_bytes()
        design = json.loads(content)
        book = design["book"]
        if book in result or design["split"] not in ("held_out_final", "postedit_development"):
            raise ValueError(f"Expected one supported design per book: {path}")
        groups = {}
        seen = set()
        for item in design["targets"]:
            target = item["bubble"]
            page_id, index = target.split("/")
            index = int(index) - 1
            bubbles = pages[book, page_id].bubbles
            if target in seen or not 4 <= index < len(bubbles):
                raise ValueError(f"Duplicate or invalid target {book}/{target}")
            seen.add(target)
            bubble = bubbles[index]
            if not needs_translation(bubble.text_ja) or not bubble.text_en.strip():
                raise ValueError(f"No scorable source or reference for {book}/{target}")
            groups.setdefault(page_id, []).append({
                "bubble_id": f"{book}/{target}",
                "text_ja": bubble.text_ja,
                "reference_en": bubble.text_en,
            })
        if not groups:
            raise ValueError(f"No targets in {path}")
        result[book] = {"split": design["split"], "design_sha256": hashlib.sha256(content).hexdigest(), "pages": groups}
    return result


async def load_translator(method: str):
    if method == "nllb":
        import torch
        import yaml
        from huggingface_hub import snapshot_download

        config = yaml.safe_load((ROOT / "configs" / "pipeline" / "baseline.yaml").read_text(encoding="utf-8"))
        options = dict(config["translator"])
        if options.pop("name") != "nllb":
            raise ValueError("Expected the NLLB team baseline configuration")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        snapshot = Path(snapshot_download(
            options["model"], revision=NLLB_REVISION, ignore_patterns=[".gitattributes", "README.md"],
        ))
        translator = NLLBTranslator(device=device, **(options | {"model": str(snapshot)}))

        async def translate(texts):
            return translator.translate(texts)

        return translate, {
            "model": options["model"], "model_revision": snapshot.name, "device": device,
            "translator_config": options,
        }

    commit = subprocess.check_output(["git", "-C", str(MIT), "rev-parse", "HEAD"], text=True).strip()
    if commit != MIT_REVISION:
        raise ValueError("Installed MIT revision differs from the archived baseline")
    sys.path.insert(0, str(MIT))
    from manga_translator.translators.sugoi import SugoiTranslator

    translator = SugoiTranslator()
    if not translator.is_downloaded():
        raise FileNotFoundError("The archived MIT Sugoi model files are unavailable")
    await translator.load("JPN", "ENG", "cpu")
    weights = MIT / "models" / "translators" / "sugoi" / "big-ja-en" / "model.bin"
    with weights.open("rb") as checkpoint:
        checksum = hashlib.file_digest(checkpoint, "sha256").hexdigest()

    async def translate(texts):
        return await translator.translate("JPN", "ENG", texts)

    return translate, {"model": "MIT Sugoi V4", "mit_revision": commit, "device": "cpu", "weights_sha256": checksum}


def evaluate_reply(reply: str):
    from scripts.run_context_translation_pilot import CJK

    text = reply.strip()
    if not text or text == "<ENGLISH>":
        return "", "empty_translation"
    if CJK.search(text) or not re.search("[A-Za-z]", text):
        return "", "non_english_script"
    return text, None


def score(rows):
    metric = CHRF()
    result = metric.corpus_score([row["prediction_en"] for row in rows], [[row["reference_en"] for row in rows]])
    reasons = Counter(row["response_issue"] for row in rows if row["response_issue"])
    return {
        "scored": len(rows), "chrf": result.score, "failures": sum(reasons.values()),
        "failure_reasons": dict(reasons), "metric_signature": str(metric.get_signature()),
    }


def load_comet():
    import torch
    from comet import load_from_checkpoint
    from huggingface_hub import hf_hub_download

    checkpoint = hf_hub_download(COMET_MODEL, "checkpoints/model.ckpt", revision=COMET_REVISION)
    model = load_from_checkpoint(checkpoint)
    gpus = int(torch.cuda.is_available())

    def predict(triplets):
        return model.predict(triplets, batch_size=16, gpus=gpus, progress_bar=False, num_workers=0).scores

    return predict


def score_saved(specs, predict):
    """Align the same bubbles across methods and run COMET on their valid intersection."""
    sources = {}
    predictions = defaultdict(dict)
    archives = {}
    for method, path, field in specs:
        if path not in archives:
            content = Path(path).read_bytes()
            archives[path] = (json.loads(content), hashlib.sha256(content).hexdigest())
        rows, _ = archives[path]
        parents = field.split(".")
        for row in rows:
            key = row["bubble_id"]
            reference = row["reference_en"]
            japanese = row.get("text_ja")
            previous_ja, previous_ref = sources.get(key, (None, reference))
            if previous_ref != reference or (previous_ja and japanese and previous_ja != japanese):
                raise ValueError(f"Different source or reference for {key}")
            sources[key] = (japanese or previous_ja, reference)
            result = row
            for part in parents[:-1]:
                result = result[part]
            translation = result[parents[-1]]
            issue = result.get("response_issue") if parents[-1] == "prediction_en" else None
            if key in predictions[method]:
                raise ValueError(f"Duplicate prediction for {method}: {key}")
            predictions[method][key] = {
                "reference_en": reference, "prediction_en": translation,
                "response_issue": None if translation.strip() else (issue or "empty_translation"),
            }
    if not sources or any(set(rows) != sources.keys() for rows in predictions.values()):
        raise ValueError("Every method must cover the same bubble IDs")
    if any(not japanese or not reference for japanese, reference in sources.values()):
        raise ValueError("Every bubble must have source Japanese and a reference")
    shared = [key for key in sources if all(not rows[key]["response_issue"] for rows in predictions.values())]
    if not shared:
        raise ValueError("No bubbles have valid outputs from all methods")

    triplets = {
        method: [(sources[key][0], rows[key]["prediction_en"], sources[key][1]) for key in shared]
        for method, rows in predictions.items()
    }
    unique = dict.fromkeys(triplet for group in triplets.values() for triplet in group)
    values = predict([dict(zip(("src", "mt", "ref"), item)) for item in unique])
    if not all(math.isfinite(value) for value in values):
        raise ValueError("COMET produced nonfinite scores")
    by_text = dict(zip(unique, values, strict=True))
    by_method = {
        method: {key: by_text[item] for key, item in zip(shared, group, strict=True)}
        for method, group in triplets.items()
    }

    def summarize(keys):
        results = {}
        for method, rows in predictions.items():
            scores = [by_method[method][key] for key in keys if key in by_method[method]]
            results[method] = {
                **score([rows[key] for key in keys]), "comet": fmean(scores) if scores else None,
                "comet_scored": len(scores),
            }
        return results

    books = defaultdict(list)
    for key in sources:
        books[key.split("/", 1)[0]].append(key)
    return {
        "comet": {"model": COMET_MODEL, "revision": COMET_REVISION, "package": version("unbabel-comet"),
                  "sample": "same bubbles with valid output from every compared method"},
        "inputs": [{"method": method, "path": path, "field": field, "sha256": archives[path][1]}
                   for method, path, field in specs],
        "books": {book: summarize(keys) for book, keys in books.items()},
        "pooled": summarize(sources),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--method", choices=("nllb", "sugoi"))
    mode.add_argument("--score-only", action="append", nargs=3, metavar=("METHOD", "FILE", "FIELD"),
                      help="Score archived predictions with chrF and COMET. Repeat for each prediction source.")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "openmantra")
    parser.add_argument("--designs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, help="Output directory for translation or JSON file for scoring")
    args = parser.parse_args()
    if args.score_only:
        if args.designs or (args.output and args.output.is_dir()):
            parser.error("Use --score-only with an optional output JSON file and without --designs")
        summary = score_saved(args.score_only, load_comet())
        content = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        if args.output is None:
            print(content, end="")
            return
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as pending:
            temporary = Path(pending.name)
            pending.write(content)
        try:
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
        return
    if not args.designs or args.output is None:
        parser.error("--method requires --designs and --output")
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    asyncio.run(run_translation(args))


async def run_translation(args):
    from scripts.run_context_translation_pilot import markdown_cell

    books = aligned_books(args.dataset, args.designs)
    splits = {item["split"] for item in books.values()}
    if len(splits) != 1:
        raise ValueError("All books in a run must have one data split")
    print(f"Loading {args.method}...", flush=True)
    translate, settings = await load_translator(args.method)
    results = {}
    rows = []
    for book, design in books.items():
        book_rows = []
        for batch in design["pages"].values():
            translations = await translate([row["text_ja"] for row in batch])
            for row, raw in zip(batch, translations, strict=True):
                prediction, issue = evaluate_reply(raw)
                book_rows.append({**row, "prediction_en": prediction, "response_issue": issue, "raw_response": raw})
        results[book] = {
            **score(book_rows), "pages": len(design["pages"]), "design_sha256": design["design_sha256"],
        }
        rows.extend(book_rows)
        print(f"{args.method} {book}: {len(book_rows)} regions, chrF {results[book]['chrf']:.2f}", flush=True)
    summary = {
        "method": args.method, "split": splits.pop(), "context_bubbles": 0,
        **settings, "annotation_sha256": hashlib.sha256((args.dataset / "annotation.json").read_bytes()).hexdigest(),
        "books": results, "pooled": score(rows),
    }
    args.output.mkdir(parents=True)
    for filename, data in (("summary.json", summary), ("predictions.json", rows)):
        (args.output / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    table = [
        f"# {args.method.upper()} final test", "",
        "| Bubble | Japanese | Human English | Prediction |",
        "|---|---|---|---|",
    ]
    for row in rows:
        prediction = row["prediction_en"] or f"[{row['response_issue']}]"
        values = (row["bubble_id"], row["text_ja"], row["reference_en"], prediction)
        table.append("| " + " | ".join(markdown_cell(value) for value in values) + " |")
    (args.output / "comparison.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print(f"{args.method}: total chrF {summary['pooled']['chrf']:.2f}", flush=True)


if __name__ == "__main__":
    main()
