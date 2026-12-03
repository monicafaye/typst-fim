#!/usr/bin/env python3
"""Build held-out eval cases from the eval split.

Each case records the file path, the span offsets, and trimmed context. The metrics step
splices a completion into the original file at [start, end) and compiles it.

    python scripts/05_make_eval.py --per-category 70
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from typstfim.evalcases import cases_for_file, select_cases  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=ROOT / "manifests/sources.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "work/eval_cases.jsonl")
    ap.add_argument("--per-category", type=int, default=70)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    recs = [r for r in map(json.loads, args.manifest.open()) if r["split"] == "eval"]
    by_id = {r["id"]: r for r in recs}
    per_file = []
    for r in recs:
        text = (ROOT / r["path"]).read_text(encoding="utf-8")
        rng = random.Random(f"{args.seed}:{r['id']}")
        per_file.append((r["id"], r.get("split_key", r["group"]), cases_for_file(text, r["id"], rng)))
    cases = select_cases(per_file, args.per_category, args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for c in cases:
            r = by_id[c["file_id"]]
            c["path"], c["root"] = r["path"], r["root"]
            f.write(json.dumps(c) + "\n")

    split_keys = {r.get("split_key", r["group"]) for r in recs}
    case_files = {c["file_id"] for c in cases}
    case_keys = {by_id[fid].get("split_key", by_id[fid]["group"]) for fid in case_files}
    print(
        f"eval split: files={len(recs)} raw_groups={len({r['group'] for r in recs})} "
        f"split_keys={len(split_keys)} | selected: cases={len(cases)} "
        f"files={len(case_files)} split_keys={len(case_keys)}"
    )
    print("categories:", dict(collections.Counter(c["category"] for c in cases)))


if __name__ == "__main__":
    main()
