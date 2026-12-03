"""Train, validation, and eval split by group (package or repo), never by file."""

from __future__ import annotations

import hashlib
from urllib.parse import urlparse

SPLIT_SEED = "typst-fim-v1"

_TWO_SEGMENT_HOSTS = frozenset({"github.com", "bitbucket.org", "codeberg.org", "git.sr.ht"})
_PATH_STOP = frozenset({"tree", "blob", "src", "raw", "-", "commit", "commits", "releases", "issues"})


def normalize_repo_url(url: str) -> str | None:
    """Normalize a repository URL to `<host>/<owner>/<repo>` (lowercased, no `.git`).

    Returns None if `url` does not contain a host and repository path.
    """
    raw = url.strip()
    if not raw or "://" not in raw:
        return None
    parsed = urlparse(raw)
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    if not host:
        return None
    parts = [p for p in parsed.path.split("/") if p]
    if not parts:
        return None
    kept: list[str] = []
    for seg in parts:
        if seg in _PATH_STOP:
            break
        kept.append(seg)
    if not kept:
        return None
    if host in _TWO_SEGMENT_HOSTS and len(kept) >= 2:
        kept = kept[:2]
    kept[-1] = kept[-1].removesuffix(".git")
    return f"{host}/{'/'.join(s.lower() for s in kept)}"


def canonical_group(group: str, repository: str | None = None) -> str:
    """Normalize package and repository identifiers to a shared split key.

    When `repository` is a valid URL (such as the `repository` field from `typst.toml`),
    both `packages/<name>` and the upstream `Typst-Train` GitHub repository URL normalize
    to the same `<host>/<owner>/<repo>` key so upstream repositories, monorepos, and their
    published Typst packages always land in the same split while unrelated repositories with
    generic names (such as `cv` or `resume`) stay distinct.
    """
    if repository:
        norm = normalize_repo_url(repository)
        if norm:
            return norm
    norm = normalize_repo_url(group)
    if norm:
        return norm
    g = group.strip().rstrip("/")
    if g.endswith(".git"):
        g = g[:-4]
    return g.lower()


def assign_split(group: str, seed: str = SPLIT_SEED, repository: str | None = None) -> str:
    """90% train, 5% val, 5% eval, decided by a hash of the canonical group key."""
    key = canonical_group(group, repository=repository)
    digest = hashlib.sha1(f"{seed}:{key}".encode()).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < 90:
        return "train"
    if bucket < 95:
        return "val"
    return "eval"
