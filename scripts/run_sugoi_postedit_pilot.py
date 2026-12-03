"""Compare frozen Sugoi drafts with zero-shot, minimal Qwen post-editing."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from sacrebleu.metrics import CHRF
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.run_context_translation_pilot import load_targets, markdown_cell, parse_numbered_translation, short_id


ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("0", "4")
SYSTEM_PROMPT = (
    "You are a conservative Japanese-to-English manga translation editor. Review only the target bubble. "
    "Context contains earlier Japanese bubbles in reading order and may clarify what the target means. "
    "Preserve factual meaning, the speaker and listener, names, quantities, and tone. "
    "If the draft already conveys the target's meaning in readable English, reply KEEP even if other wordings are possible. "
    "If there is a concrete translation error, make the smallest change that fixes it. "
    "Do not translate previous bubbles or add explanations. Return one JSON object containing only id and translation. "
    "The translation value must be KEEP or the corrected English target bubble."
)


def messages(row: dict, window: int) -> list[dict]:
    previous = row["previous_bubbles"][-window:] if window else []
    target = {"id": short_id(row["bubble_id"]), "ja": row["text_ja"], "draft_en": row["draft_en"]}
    context = [{"id": short_id(item["bubble_id"]), "ja": item["text_ja"]} for item in previous]
    body = json.dumps({"context": context, "target": target}, ensure_ascii=False, indent=2)
    template = json.dumps({"id": target["id"], "translation": "<ENGLISH>"})
    body += f"\n\nUse this exact structure. Replace <ENGLISH> with KEEP or corrected English:\n{template}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": body}]


def apply_reply(row: dict, raw: str) -> dict:
    edited, issue = parse_numbered_translation(raw, short_id(row["bubble_id"]))
    if issue:
        decision = "invalid"
    elif edited.casefold() == "keep":
        decision = "keep"
    else:
        decision = "edit"
    output = edited if decision == "edit" else row["draft_en"]
    return {
        "raw_response": raw, "decision": decision, "response_issue": issue,
        "prediction_en": output, "changed": output != row["draft_en"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--drafts", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "openmantra")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    design_bytes = args.design.read_bytes()
    design = json.loads(design_bytes)
    if design["windows"] != [0, 4] or design["split"] != "postedit_development":
        raise ValueError("Expected the frozen development post-editing design with k=0/4")
    rows = load_targets(args.dataset, design)
    source_bytes = (args.drafts / "predictions.json").read_bytes()
    draft_rows = {draft["bubble_id"]: draft for draft in json.loads(source_bytes)}
    draft_summary = json.loads((args.drafts / "summary.json").read_bytes())
    annotation_hash = hashlib.sha256((args.dataset / "annotation.json").read_bytes()).hexdigest()
    if draft_summary["method"] != "sugoi" or draft_summary["annotation_sha256"] != annotation_hash:
        raise ValueError("Expected matching archived Sugoi drafts")
    for row in rows:
        draft = draft_rows[row["bubble_id"]]
        if (draft["text_ja"], draft["reference_en"]) != (row["text_ja"], row["reference_en"]):
            raise ValueError(f"Draft source or reference differs: {row['bubble_id']}")
        if draft["response_issue"]:
            raise ValueError(f"No usable Sugoi draft for {row['bubble_id']}")
        row["draft_en"] = draft["prediction_en"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else (
        torch.float16 if device == "cuda" else torch.float32
    )
    snapshot = Path(snapshot_download(
        design["model"], revision=args.revision,
        allow_patterns=["*.json", "*.safetensors", "merges.txt", "*.jinja"],
    ))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, padding_side="left")
    print(f"Loading the editor on {device} ({dtype})", flush=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, dtype=dtype).to(device).eval()
    generation = deepcopy(model.generation_config)
    generation.do_sample = False
    generation.num_beams = 1
    generation.max_new_tokens = design["max_new_tokens"]
    generation.temperature = generation.top_p = generation.top_k = None
    metric = CHRF()
    references = [[row["reference_en"] for row in rows]]
    metrics = {"sugoi": {"chrf": metric.corpus_score([row["draft_en"] for row in rows], references).score}}
    batch_size = 4 if device == "cuda" else 1
    for window in design["windows"]:
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            prompts = [
                tokenizer.apply_chat_template(messages(row, window), tokenize=False, add_generation_prompt=True)
                for row in batch
            ]
            inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
            with torch.inference_mode():
                output = model.generate(**inputs, generation_config=generation)
            replies = tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for row, raw in zip(batch, replies, strict=True):
                row["conditions"][str(window)] = apply_reply(row, raw)
        final = [row["conditions"][str(window)] for row in rows]
        decisions = Counter(item["decision"] for item in final)
        metrics[f"postedit_k{window}"] = {
            "chrf": metric.corpus_score([item["prediction_en"] for item in final], references).score,
            "decisions": dict(decisions), "changes": sum(item["changed"] for item in final),
            "response_issues": dict(Counter(item["response_issue"] for item in final if item["response_issue"])),
        }
        print(f"postedit k={window}: {metrics[f'postedit_k{window}']}", flush=True)
    summary = {
        "book": design["book"], "split": design["split"], "scored": len(rows),
        "model": design["model"], "model_revision": snapshot.name, "device": device, "dtype": str(dtype),
        "max_new_tokens": generation.max_new_tokens, "do_sample": generation.do_sample,
        "system_prompt": SYSTEM_PROMPT, "sugoi_revision": draft_summary["mit_revision"],
        "sugoi_weights_sha256": draft_summary["weights_sha256"],
        "annotation_sha256": annotation_hash, "design_sha256": hashlib.sha256(design_bytes).hexdigest(),
        "source_predictions_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "metric_signature": str(metric.get_signature()), "conditions": metrics,
    }

    args.output.mkdir(parents=True)
    for name, data in (("summary.json", summary), ("predictions.json", rows)):
        (args.output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    table = [
        "# Sugoi draft and zero-shot post-editing pilot", "",
        "| Bubble | Group | Japanese | Human English | Sugoi | Qwen edit k=0 | Qwen edit k=4 |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        values = [row["bubble_id"], row["group"], row["text_ja"], row["reference_en"], row["draft_en"]]
        for k in CONDITIONS:
            result = row["conditions"][k]
            values.append(f"{result['prediction_en']} ({result['decision']})")
        table.append("| " + " | ".join(markdown_cell(value) for value in values) + " |")
    (args.output / "comparison.md").write_text("\n".join(table) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
