#!/usr/bin/env python3
"""Collect candidate .typ files from typst/packages and the Typst-Train dataset.

Applies the license allowlist and the quality filter. Writes one JSON line per candidate
to work/candidates.jsonl. Paths are relative to the repo root.

    python scripts/01_collect.py
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from typstfim.licenses import allowed, normalize_github_license  # noqa: E402
from typstfim.quality import quality_ok  # noqa: E402


def fid(*parts: str) -> str:
    return hashlib.sha1("\0".join(parts).encode()).hexdigest()[:16]


def version_key(p: Path) -> tuple:
    return tuple(int(x) if x.isdigit() else 0 for x in p.name.split("."))


def rel(p: Path) -> str:
    return str(p.resolve().relative_to(ROOT))


def collect_packages(pkg_dir: Path, drops: collections.Counter, out: list[dict]) -> None:
    for pkg in sorted(p for p in pkg_dir.iterdir() if p.is_dir()):
        versions = sorted((v for v in pkg.iterdir() if v.is_dir()), key=version_key)
        if not versions:
            continue
        latest = versions[-1]
        try:
            pkg_meta = tomllib.loads((latest / "typst.toml").read_text())["package"]
            lic = pkg_meta.get("license", "")
        except Exception:
            drops["packages:bad_manifest"] += 1
            continue
        repo_url = (pkg_meta.get("repository") or "").strip()
        if not repo_url:
            homepage = (pkg_meta.get("homepage") or "").strip()
            if any(h in homepage.lower() for h in ("github.com/", "gitlab.com/", "codeberg.org/", "git.sr.ht/")):
                repo_url = homepage
        if not allowed(lic):
            drops["packages:license"] += sum(1 for _ in latest.rglob("*.typ"))
            continue
        for f in sorted(latest.rglob("*.typ")):
            if not f.is_file():
                continue
            try:
                text = f.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                drops["packages:decode"] += 1
                continue
            ok, why = quality_ok(text)
            if not ok:
                drops[f"packages:{why}"] += 1
                continue
            out.append(
                {
                    "id": fid("packages", pkg.name, str(f.relative_to(latest))),
                    "source": "packages",
                    "group": f"packages/{pkg.name}",
                    "repository": repo_url,
                    "name": f"{pkg.name}/{latest.name}/{f.relative_to(latest)}",
                    "license": lic,
                    "path": rel(f),
                    "root": rel(latest),
                    "chars": len(text),
                    "sha256": hashlib.sha256(text.encode()).hexdigest(),
                }
            )


def collect_prior(prior_json: Path, files_dir: Path, drops: collections.Counter, out: list[dict]) -> None:
    data = json.loads(prior_json.read_text())
    for row in data:
        if row.get("language") != "typst":
            continue
        lic = normalize_github_license(row.get("license", ""))
        if lic is None:
            drops["prior:license"] += 1
            continue
        text = row["content"]
        ok, why = quality_ok(text)
        if not ok:
            drops[f"prior:{why}"] += 1
            continue
        file_id = fid("prior", row["repo"], row["file"])
        d = files_dir / file_id
        d.mkdir(parents=True, exist_ok=True)
        path = d / "main.typ"
        path.write_text(text, encoding="utf-8")
        out.append(
            {
                "id": file_id,
                "source": "typst-train",
                "group": row["repo"],
                "repository": row["repo"],
                "name": row["file"],
                "license": lic,
                "path": rel(path),
                "root": rel(d),
                "chars": len(text),
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packages", type=Path, default=ROOT / "data/packages/packages/preview")
    ap.add_argument("--prior", type=Path, default=ROOT / "data/prior/typst_train.json")
    ap.add_argument("--prior-files", type=Path, default=ROOT / "data/prior/files")
    ap.add_argument("--out", type=Path, default=ROOT / "work/candidates.jsonl")
    args = ap.parse_args()

    drops: collections.Counter = collections.Counter()
    out: list[dict] = []
    collect_packages(args.packages, drops, out)
    collect_prior(args.prior, args.prior_files, drops, out)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")

    by_source = collections.Counter(r["source"] for r in out)
    mb = collections.Counter()
    for r in out:
        mb[r["source"]] += r["chars"]
    print(f"candidates={len(out)}")
    for s, c in by_source.items():
        print(f"  {s}: files={c} MB={mb[s] / 1e6:.1f} groups={len({r['group'] for r in out if r['source'] == s})}")
    print("dropped:")
    for k, v in sorted(drops.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
