"""Score a k=4 translation with k=0 fallback on cached numbered-prompt outputs."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from sacrebleu.metrics import CHRF


def markdown_cell(value: str) -> str:
    return " ".join(value.split()).replace("|", "\\|")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")

    source_summary = json.loads((args.source / "summary.json").read_bytes())
    predictions = (args.source / "predictions.json").read_bytes()
    rows = json.loads(predictions)
    if source_summary["prompt_version"] != "v2" or not rows or len(rows) != source_summary["scored"]:
        raise ValueError("Expected a complete numbered-prompt run")
    if len({row["bubble_id"] for row in rows}) != len(rows):
        raise ValueError("Expected distinct bubble IDs")

    references = [[row["reference_en"] for row in rows]]
    metric = CHRF()
    metrics = {}
    for window, saved in source_summary["conditions"].items():
        conditions = [row["conditions"][window] for row in rows]
        translations = [value["prediction_en"] for value in conditions]
        if any(bool(value["prediction_en"]) != (value["response_issue"] is None) for value in conditions):
            raise ValueError(f"Response checks and scored translations disagree at k={window}")
        score = metric.corpus_score(translations, references).score
        failures = sum(not value for value in translations)
        if not math.isclose(score, saved["chrf"], abs_tol=1e-9) or failures != saved["empty_predictions"]:
            raise ValueError(f"Archived metrics differ at k={window}")
        metrics[f"k={window}"] = {"chrf": score, "failures": failures, "scored": len(rows)}
    if str(metric.get_signature()) != source_summary["metric_signature"]:
        raise ValueError("Metric settings differ from the archived run")

    fallback_rows = []
    for row in rows:
        primary = row["conditions"]["4"]
        use_fallback = primary["response_issue"] is not None
        selected = row["conditions"]["0"] if use_fallback else primary
        fallback_rows.append({
            "bubble_id": row["bubble_id"],
            "reference_en": row["reference_en"],
            "source_window": 0 if use_fallback else 4,
            "fallback_trigger": primary["response_issue"],
            "response_issue": selected["response_issue"],
            "prediction_en": selected["prediction_en"],
        })
    translations = [row["prediction_en"] for row in fallback_rows]
    switched = [row for row in fallback_rows if row["source_window"] == 0]
    failures = sum(not value for value in translations)
    metrics["k=4+fallback"] = {
        "chrf": metric.corpus_score(translations, references).score,
        "failures": failures,
        "scored": len(rows),
    }
    summary = {
        "book": source_summary["book"],
        "split": source_summary["split"],
        "model": source_summary["model"],
        "model_revision": source_summary["model_revision"],
        "prompt_version": source_summary["prompt_version"],
        "metric_signature": str(metric.get_signature()),
        "source_predictions_sha256": hashlib.sha256(predictions).hexdigest(),
        "policy": "Use k=4 after validation; if it fails, use the validated k=0 translation for the same bubble.",
        "conditions": metrics,
        "fallback_attempts": len(switched),
        "recovered": sum(row["response_issue"] is None for row in switched),
        "fallback_triggers": dict(Counter(row["fallback_trigger"] for row in switched)),
        "remaining_failures": [row["bubble_id"] for row in fallback_rows if row["response_issue"]],
    }

    args.output.mkdir(parents=True)
    for name, data in (("summary.json", summary), ("predictions.json", fallback_rows)):
        (args.output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    table = [
        "# Context translation fallback", "",
        "| Condition | chrF | Failed outputs |", "|---|---:|---:|",
    ]
    for name, value in metrics.items():
        table.append(f"| {name} | {value['chrf']:.2f} | {value['failures']} / {len(rows)} |")
    table.extend([
        "", "## Fallback attempts", "",
        "| Bubble | k=4 failure | Human English | Fallback result |",
        "|---|---|---|---|",
    ])
    for row in switched:
        values = [row["bubble_id"], row["fallback_trigger"], row["reference_en"],
                  row["prediction_en"] or f"[{row['response_issue']}]"]
        table.append("| " + " | ".join(markdown_cell(value) for value in values) + " |")
    (args.output / "comparison.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print(f"{summary['book']}: chrF {metrics['k=4+fallback']['chrf']:.2f}; "
          f"recovered {summary['recovered']}/{len(switched)}; {failures}/{len(rows)} failures",
          flush=True)


if __name__ == "__main__":
    main()
