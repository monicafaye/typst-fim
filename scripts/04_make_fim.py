#!/usr/bin/env python3
"""Build fill-in-the-middle training examples for the train and val splits.

Outputs, per split, in work/:
  fim_<split>.jsonl    {"id", "kind", "prompt", "completion"}   loss on completion only
  plain_<split>.jsonl  {"id", "kind", "text"}                   ordinary next-token text

    python scripts/04_make_fim.py
    python scripts/04_make_fim.py --sample 100 --out-dir work/sample
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from typstfim.fim import build_examples  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=ROOT / "manifests/sources.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "work")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0, help="limit files per split")
    args = ap.parse_args()

    recs = [json.loads(line) for line in args.manifest.open()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        files = [r for r in recs if r["split"] == split]
        if args.sample:
            files = files[: args.sample]
        kinds: collections.Counter = collections.Counter()
        n_fim = n_plain = chars = 0
        with (args.out_dir / f"fim_{split}.jsonl").open("w") as ff, (
            args.out_dir / f"plain_{split}.jsonl"
        ).open("w") as fp:
            for r in files:
                text = (ROOT / r["path"]).read_text(encoding="utf-8")
                fim, plain = build_examples(text, r["id"], seed=args.seed)
                for ex in fim:
                    ff.write(json.dumps(ex) + "\n")
                    kinds[ex["kind"]] += 1
                    chars += len(ex["prompt"]) + len(ex["completion"])
                for ex in plain:
                    fp.write(json.dumps(ex) + "\n")
                    chars += len(ex["text"])
                n_fim += len(fim)
                n_plain += len(plain)
        print(f"{split}: files={len(files)} fim={n_fim} plain={n_plain} MB={chars / 1e6:.1f}")
        print(f"  kinds: {dict(kinds.most_common())}")


if __name__ == "__main__":
    main()
