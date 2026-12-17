"""CLI entrypoint for batch procurement processing (produces evaluate.py-compatible JSON)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.pipeline import ProcurementPipeline


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoSnab AI Procurement CLI")
    parser.add_argument("--input", "-i", type=Path, default=ROOT / "examples.json", help="Input JSON array of requests")
    parser.add_argument("--output", "-o", type=Path, default=ROOT / "submission.json", help="Output submission JSON path")
    parser.add_argument("--catalog", type=Path, default=ROOT / "catalog.json", help="Path to catalog.json")
    parser.add_argument("--synonyms", type=Path, default=ROOT / "synonyms.json", help="Path to synonyms.json")
    parser.add_argument(
        "--mode",
        choices=["hybrid", "llm_only", "fast_path_only"],
        default="hybrid",
        help="NLU routing mode (default: hybrid)",
    )
    parser.add_argument("--model", type=str, default=None, help="Override OpenRouter model id")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent workers for batch requests")
    parser.add_argument("--detailed-output", type=Path, default=None, help="Optional path to save full UI/debug results")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        requests_list = json.load(f)

    t0 = time.perf_counter()
    pipeline = ProcurementPipeline(
        catalog_path=args.catalog,
        synonyms_path=args.synonyms,
        mode=args.mode,
        model=args.model,
    )
    results = pipeline.process_batch(requests_list, max_workers=args.workers)
    elapsed = time.perf_counter() - t0

    submission = [r.to_submission_dict() for r in results]
    args.output.write_text(json.dumps(submission, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.detailed_output:
        args.detailed_output.write_text(
            json.dumps([r.model_dump() for r in results], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    counts: dict[str, int] = {}
    for r in results:
        counts[r.nlu_source] = counts.get(r.nlu_source, 0) + 1

    print(
        f"Processed {len(results)} requests in {elapsed:.2f}s | "
        f"NLU routing: {counts} | saved to {args.output}"
    )


if __name__ == "__main__":
    main()
