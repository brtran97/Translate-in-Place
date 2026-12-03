"""Validate and summarize the archived MIT typesetting evaluation."""

import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "mit_balloon_dream_renderers"
EVAL = OUTPUT / "evaluation"
RENDERERS = ("default", "manga2eng", "manga2eng_pillow")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    comparison = read_json(OUTPUT / "run_summary.json")
    traced = read_json(EVAL / "trace.json")
    annotated = read_json(EVAL / "overflow_review.json")
    expected = {page["page"]: page["text_regions"] for page in comparison["pages"] if page["text_regions"]}
    pages = traced["pages"]
    reviewed = annotated["pages"]
    if traced["mit_commit"] != comparison["mit_commit"] or pages.keys() != expected.keys() or reviewed.keys() != expected.keys():
        raise ValueError("Trace, review, and saved renderer outputs must cover the same pages and commit")

    per_page = {}
    sizes = {name: [] for name in RENDERERS}
    cutoff = traced["small_type_threshold"]
    for page, records in pages.items():
        if [record["id"] for record in records] != list(range(1, expected[page] + 1)):
            raise ValueError(f"Missing or duplicate region IDs on page {page}")
        if set(reviewed[page]) != set(RENDERERS):
            raise ValueError(f"Missing renderer labels on page {page}")
        per_page[page] = {}
        for name in RENDERERS:
            flagged = reviewed[page][name]
            if len(set(flagged)) != len(flagged) or not set(flagged) <= set(range(1, expected[page] + 1)):
                raise ValueError(f"Invalid overflow IDs: {page}/{name}")
            regions = [record["renderers"][name] for record in records]
            sizes[name].extend(region["cap_px_at_768"] for region in regions)
            per_page[page][name] = {
                "overflow_or_collision": len(flagged),
                "split_word": sum(bool(region["split_words"]) for region in regions),
                "small_type": sum(region["cap_px_at_768"] < cutoff for region in regions),
            }

    total = sum(expected.values())
    results = {}
    for name, heights in sizes.items():
        counts = {
            metric: sum(page[name][metric] for page in per_page.values())
            for metric in ("overflow_or_collision", "split_word", "small_type")
        }
        results[name] = {
            metric: {
                "regions": count,
                "percent": round(100 * count / total, 2),
                "affected_pages": sum(page[name][metric] > 0 for page in per_page.values()),
            }
            for metric, count in counts.items()
        }
        results[name]["cap_px_at_768"] = {
            "minimum": min(heights),
            "median": median(heights),
            "below_8": sum(height < 8 for height in heights),
            "below_9": sum(height < 9 for height in heights),
            "below_10": sum(height < 10 for height in heights),
        }
    summary = {
        "mit_commit": traced["mit_commit"],
        "pages": len(expected),
        "text_regions": total,
        "small_type_threshold": cutoff,
        "renderers": results,
        "per_page": per_page,
    }
    (EVAL / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "per_page"}, indent=2))


if __name__ == "__main__":
    main()
