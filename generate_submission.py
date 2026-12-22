"""
Generate submission.jsonl for the 30 canonical pairs in dataset/expanded/test_pairs.json.

Usage:
    python generate_submission.py
    python generate_submission.py --dataset-dir dataset/expanded --out submission.jsonl
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bot import compose


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as fp:
        return json.load(fp)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 30-line submission.jsonl")
    parser.add_argument("--dataset-dir", default="dataset/expanded", help="Expanded dataset directory")
    parser.add_argument("--out", default="submission.jsonl", help="Output JSONL path")
    parser.add_argument("--workers", type=int, default=2, help="Parallel composition workers")
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds to wait between items (use ~4.5 for free-tier Gemini RPM)")
    parser.add_argument("--retry-fallbacks", action="store_true", help="Only re-run rows in existing --out whose rationale starts with Fallback")
    args = parser.parse_args()

    ds_dir = Path(args.dataset_dir)
    test_pairs = load_json(ds_dir / "test_pairs.json")["pairs"]

    categories: dict[str, dict] = {}
    for cat_file in (ds_dir / "categories").glob("*.json"):
        data = load_json(cat_file)
        categories[data["slug"]] = data

    def _run_pair(pair: dict) -> dict:
        if args.delay > 0:
            import time
            time.sleep(args.delay)
        merchant = load_json(ds_dir / "merchants" / f"{pair['merchant_id']}.json")
        trigger = load_json(ds_dir / "triggers" / f"{pair['trigger_id']}.json")
        customer = (
            load_json(ds_dir / "customers" / f"{pair['customer_id']}.json")
            if pair.get("customer_id")
            else None
        )
        category = categories[merchant["category_slug"]]
        composed = compose(category, merchant, trigger, customer)
        return {
            "test_id": pair["test_id"],
            **composed,
        }

    out_path = Path(args.out)
    if args.retry_fallbacks and out_path.exists():
        existing = {
            row["test_id"]: row
            for row in (json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip())
        }
        rows = []
        for pair in test_pairs:
            cur = existing.get(pair["test_id"])
            if cur and not str(cur.get("rationale", "")).startswith("Fallback"):
                rows.append(cur)
            else:
                rows.append(_run_pair(pair))
    elif args.delay > 0 or args.workers <= 1:
        rows = [_run_pair(pair) for pair in test_pairs]
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_run_pair, test_pairs))

    with open(out_path, "w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")

    fb = [r["test_id"] for r in rows if str(r.get("rationale", "")).startswith("Fallback")]
    print(f"Wrote {len(rows)} lines to {out_path} (fallbacks: {len(fb)})")


if __name__ == "__main__":
    main()
