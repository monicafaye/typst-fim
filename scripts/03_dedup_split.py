#!/usr/bin/env python3
"""Deduplicate compiled files and assign splits. Writes manifests/sources.jsonl.

Keeps only files that compiled. Removes exact duplicates (whitespace-normalized) and near
duplicates (MinHash on 5-token shingles, Jaccard 0.8). typst/packages files come first so
that when a template appears in both sources the pinned package copy wins. The split hashes
the canonical project name across both packages and GitHub URLs so a package and its upstream
repository land in the same split.

    python scripts/03_dedup_split.py
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from typstfim.dedup import Deduper  # noqa: E402
from typstfim.split import assign_split, canonical_group  # noqa: E402

PRIORITY = {"packages": 0, "typst-train": 1}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=Path, default=ROOT / "work/candidates.jsonl")
    ap.add_argument("--compiled", type=Path, default=ROOT / "work/compiled.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "manifests/sources.jsonl")
    ap.add_argument("--threshold", type=float, default=0.8)
    args = ap.parse_args()

    ok_ids = {r["id"] for r in map(json.loads, args.compiled.open()) if r["ok"]}
    recs = [r for r in map(json.loads, args.candidates.open()) if r["id"] in ok_ids]
    print(f"compiled ok: {len(recs)}", flush=True)
    recs.sort(key=lambda r: (PRIORITY[r["source"]], r["group"], r["name"]))

    dd = Deduper(threshold=args.threshold)
    kept = []
    for i, r in enumerate(recs):
        text = (ROOT / r["path"]).read_text(encoding="utf-8")
        if dd.add(r["id"], text):
            repo = r.get("repository") or None
            r["split_key"] = canonical_group(r["group"], repository=repo)
            r["split"] = assign_split(r["group"], repository=repo)
            kept.append(r)
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(recs)} kept={len(kept)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")

    print(f"kept={len(kept)} exact_dups={dd.exact_drops} near_dups={dd.near_drops}")
    stats: dict = collections.defaultdict(lambda: [0, 0, set()])
    for r in kept:
        s = stats[(r["split"], r["source"])]
        s[0] += 1
        s[1] += r["chars"]
        s[2].add(r["group"])
    for (split, source), (n, chars, groups) in sorted(stats.items()):
        print(f"  {split:5s} {source:12s} files={n:6d} MB={chars / 1e6:6.1f} groups={len(groups)}")
    lic = collections.Counter(r["license"] for r in kept)
    print("licenses:", dict(lic.most_common()))


if __name__ == "__main__":
    main()
