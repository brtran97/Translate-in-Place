"""Compare preceding dialogue windows with a fixed local translation model."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

import torch
import transformers
from huggingface_hub import snapshot_download
from sacrebleu.metrics import CHRF
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data.openmantra import load_openmantra
from src.pipeline.translate import needs_translation


ROOT = Path(__file__).resolve().parents[1]
SYSTEM_PROMPT_V1 = (
    "Translate Japanese manga dialogue into natural English. "
    "PREVIOUS BUBBLES, when present, are earlier dialogue in reading order and may be from different speakers. "
    "Use them to understand the target. Translate only TARGET BUBBLE. "
    "Return only the English translation, without a label or explanation."
)
SYSTEM_PROMPT_V2 = (
    "Translate exactly one Japanese manga bubble into natural English. "
    "Use context only to resolve the target's meaning. Do not translate or restate any context bubble. "
    "Translate only target.ja. Copy target.id exactly. "
    'Return a single JSON object with exactly two string keys, "id" and "translation". '
    "Write only the English translation of target.ja in the translation field. "
    "No code fences, explanation, additional bubbles, or alternate translations."
)
SYSTEM_PROMPTS = {"v1": SYSTEM_PROMPT_V1, "v2": SYSTEM_PROMPT_V2}
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff66-\uff9f]")


def load_targets(dataset: Path, design: dict) -> list[dict]:
    book = design["book"]
    pages = {
        Path(page.image_path).stem: page.bubbles
        for page in load_openmantra(dataset)
        if page.book == book
    }
    max_window = max(design["windows"])
    rows = []
    seen = set()
    for item in design["targets"]:
        page_id, number = item["bubble"].split("/")
        index = int(number) - 1
        bubbles = pages.get(page_id, [])
        if item["bubble"] in seen or not max_window <= index < len(bubbles):
            raise ValueError(f"Invalid, duplicate, or context-short target: {item['bubble']}")
        seen.add(item["bubble"])
        bubble = bubbles[index]
        if not needs_translation(bubble.text_ja) or not bubble.text_en.strip():
            raise ValueError(f"Target lacks a usable Japanese–English pair: {item['bubble']}")
        previous = [
            {"bubble_id": f"{book}/{page_id}/{position + 1:02}", "text_ja": bubbles[position].text_ja}
            for position in range(index - max_window, index)
        ]
        rows.append({
            "bubble_id": f"{book}/{item['bubble']}",
            "group": item.get("group", "eligible"),
            "focus": item.get("focus", ""),
            "text_ja": bubble.text_ja,
            "reference_en": bubble.text_en,
            "previous_bubbles": previous,
            "conditions": {},
        })
    return rows


def short_id(bubble_id: str) -> str:
    return f"B{bubble_id.rsplit('/', 1)[1]}"


def prompt_messages(row: dict, previous: list[dict], version: str) -> list[dict]:
    if version == "v2":
        target = {"id": short_id(row["bubble_id"]), "ja": row["text_ja"]}
        context = [{"id": short_id(item["bubble_id"]), "ja": item["text_ja"]} for item in previous]
        content = json.dumps({"context": context, "target": target}, ensure_ascii=False, indent=2)
        template = json.dumps({"id": target["id"], "translation": "<ENGLISH>"})
        content += f"\n\nReply in this exact structure. Replace only <ENGLISH>:\n{template}"
    else:
        dialogue = "\n".join(item["text_ja"] for item in previous) or "(none)"
        content = f"PREVIOUS BUBBLES:\n{dialogue}\n\nTARGET BUBBLE:\n{row['text_ja']}"
    return [
        {"role": "system", "content": SYSTEM_PROMPTS[version]},
        {"role": "user", "content": content},
    ]


def parse_numbered_translation(response: str, target_id: str) -> tuple[str, str | None]:
    try:
        obj = json.loads(response)
    except json.JSONDecodeError:
        return "", "invalid_json"
    if not isinstance(obj, dict) or obj.keys() != {"id", "translation"} or not isinstance(obj["translation"], str):
        return "", "invalid_schema"
    if obj["id"] != target_id:
        return "", "wrong_target_id"
    translation = obj["translation"].strip()
    if not translation or translation == "<ENGLISH>":
        return "", "empty_translation"
    if CJK.search(translation) or not re.search("[A-Za-z]", translation):
        return "", "non_english_script"
    return translation, None


def markdown_cell(value: str) -> str:
    return " ".join(value.split()).replace("|", "\\|")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "openmantra")
    parser.add_argument("--design", type=Path, default=ROOT / "configs" / "baselines" / "translation" / "context_pilot.json")
    parser.add_argument("--revision", required=True, help="Hugging Face model revision")
    parser.add_argument("--prompt-version", choices=SYSTEM_PROMPTS, default="v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")

    design_bytes = args.design.read_bytes()
    design = json.loads(design_bytes)
    windows = design["windows"]
    if not design["targets"] or windows not in ([0, 2, 4], [0, 4]):
        raise ValueError("The comparison requires a sample and windows [0, 2, 4] or [0, 4]")
    rows = load_targets(args.dataset, design)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else (
        torch.float16 if device == "cuda" else torch.float32
    )
    snapshot = Path(snapshot_download(
        design["model"], revision=args.revision, allow_patterns=["*.json", "*.safetensors", "merges.txt", "*.jinja"],
    ))
    print(f"Loading {design['model']} at {snapshot.name} on {device} ({dtype})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(snapshot, dtype=dtype).to(device).eval()
    settings = deepcopy(model.generation_config)
    settings.do_sample = False
    settings.num_beams = 1
    settings.max_new_tokens = design["max_new_tokens"]
    settings.temperature = settings.top_p = settings.top_k = None
    eos = settings.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])

    batch_size = 4 if device == "cuda" else 1
    metric = CHRF()
    references = [[row["reference_en"] for row in rows]]
    metrics = {}
    for window in windows:
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            contexts = [row["previous_bubbles"][-window:] if window else [] for row in batch]
            prompts = [
                tokenizer.apply_chat_template(
                    prompt_messages(row, context, args.prompt_version), tokenize=False, add_generation_prompt=True,
                )
                for row, context in zip(batch, contexts, strict=True)
            ]
            inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
            with torch.inference_mode():
                generated = model.generate(**inputs, generation_config=settings)
            completion_ids = generated[:, inputs["input_ids"].shape[1]:].tolist()
            translations = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
            for row, context, ids, translation in zip(batch, contexts, completion_ids, translations, strict=True):
                result = {
                    "context_ids": [item["bubble_id"] for item in context],
                    "prediction_en": translation.strip(),
                    "ended_with_eos": any(token in eos_ids for token in ids),
                }
                if args.prompt_version == "v2":
                    prediction, issue = parse_numbered_translation(translation, short_id(row["bubble_id"]))
                    result.update(prediction_en=prediction, response_issue=issue, raw_response=translation)
                row["conditions"][str(window)] = result
            done = start + len(batch)
            if done % 24 == 0 and done < len(rows):
                print(f"k={window}: {done}/{len(rows)} completed", flush=True)
        results = [row["conditions"][str(window)] for row in rows]
        predictions = [item["prediction_en"] for item in results]
        metrics[str(window)] = {
            "chrf": metric.corpus_score(predictions, references).score,
            "empty_predictions": sum(not text for text in predictions),
            "outputs_without_eos": sum(not item["ended_with_eos"] for item in results),
        }
        if args.prompt_version == "v2":
            metrics[str(window)]["response_issues"] = dict(
                Counter(item["response_issue"] for item in results if item["response_issue"])
            )
        print(f"k={window}: {len(predictions)} predictions, chrF {metrics[str(window)]['chrf']:.2f}", flush=True)

    summary = {
        "book": design["book"],
        "split": design.get("split", "development_pilot"),
        "model": design["model"],
        "model_revision": snapshot.name,
        "device": device,
        "dtype": str(dtype),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "context_source": "preceding annotated Japanese bubbles on the same page",
        "prompt_version": args.prompt_version,
        "system_prompt": SYSTEM_PROMPTS[args.prompt_version],
        "max_new_tokens": settings.max_new_tokens,
        "do_sample": settings.do_sample,
        "scored": len(rows),
        "design_sha256": hashlib.sha256(design_bytes).hexdigest(),
        "annotation_sha256": hashlib.sha256((args.dataset / "annotation.json").read_bytes()).hexdigest(),
        "metric_signature": str(metric.get_signature()),
        "conditions": metrics,
    }
    args.output.mkdir(parents=True)
    for filename, content in (("summary.json", summary), ("predictions.json", rows)):
        (args.output / filename).write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    table = [
        "# Context translation comparison",
        "",
        "| Bubble | Japanese | Human English | " + " | ".join(f"k={k}" for k in windows) + " |",
        "|" + "---|" * (len(windows) + 3),
    ]
    for row in rows:
        values = [row["bubble_id"], row["text_ja"], row["reference_en"]]
        for k in windows:
            result = row["conditions"][str(k)]
            issue = result.get("response_issue")
            values.append(f"[{issue}]" if issue else result["prediction_en"])
        table.append("| " + " | ".join(markdown_cell(value) for value in values) + " |")
    (args.output / "comparison.md").write_text("\n".join(table) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
