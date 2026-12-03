#!/usr/bin/env python3
"""Compile every candidate with the typst CLI and record which ones pass (Tier A).

Each file compiles in place with --root set to its package directory (or its own directory
for Typst-Train files). Results append to work/compiled.jsonl, so an interrupted run resumes.

    python scripts/02_compile_filter.py --workers 12
    python scripts/02_compile_filter.py --limit 50      # smoke test
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT_S = 30


def compile_one(rec: dict) -> dict:
    cmd = [
        "typst", "compile", "--format", "pdf",
        "--root", str(ROOT / rec["root"]),
        str(ROOT / rec["path"]), "/dev/null",
    ]
    start = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S)
        ok = proc.returncode == 0
        err = None if ok else proc.stderr[-400:]
    except subprocess.TimeoutExpired:
        ok, err = False, "timeout"
    return {"id": rec["id"], "ok": ok, "seconds": round(time.monotonic() - start, 3), "error": err}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=Path, default=ROOT / "work/candidates.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "work/compiled.jsonl")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    recs = [json.loads(line) for line in args.candidates.open()]
    done = set()
    if args.out.exists():
        done = {json.loads(line)["id"] for line in args.out.open()}
    todo = [r for r in recs if r["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"candidates={len(recs)} done={len(done)} todo={len(todo)}", flush=True)

    lock = threading.Lock()
    count = 0
    t0 = time.monotonic()
    with args.out.open("a") as out, ThreadPoolExecutor(args.workers) as pool:
        for res in pool.map(compile_one, todo):
            with lock:
                out.write(json.dumps(res) + "\n")
                out.flush()
                count += 1
                if count % 500 == 0:
                    rate = count / (time.monotonic() - t0)
                    print(f"  {count}/{len(todo)} ({rate:.1f} files/s)", flush=True)

    results = [json.loads(line) for line in args.out.open()]
    ok = sum(r["ok"] for r in results)
    print(f"total={len(results)} ok={ok} pass_rate={ok / max(len(results), 1):.1%}")


if __name__ == "__main__":
    main()
