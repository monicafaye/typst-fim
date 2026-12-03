"""Exact and near-duplicate removal."""

from __future__ import annotations

import hashlib
import re

from datasketch import MinHash, MinHashLSH

_TOKEN = re.compile(r"\w+|[^\w\s]")


def norm_hash(text: str) -> str:
    """SHA-256 of the text with whitespace collapsed."""
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def shingles(text: str, k: int = 5) -> list[bytes]:
    toks = _TOKEN.findall(text)
    return [" ".join(toks[i : i + k]).encode() for i in range(len(toks) - k + 1)]


def minhash(text: str, num_perm: int = 128, k: int = 5) -> MinHash | None:
    sh = shingles(text, k)
    if not sh:
        return None
    m = MinHash(num_perm=num_perm)
    m.update_batch(sh)
    return m


class Deduper:
    """Keeps the first copy of each file. Call add() in priority order."""

    def __init__(self, threshold: float = 0.8, num_perm: int = 128):
        self.num_perm = num_perm
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self.seen: set[str] = set()
        self.exact_drops = 0
        self.near_drops = 0

    def add(self, key: str, text: str) -> bool:
        """Return True if the file is new and should be kept."""
        h = norm_hash(text)
        if h in self.seen:
            self.exact_drops += 1
            return False
        self.seen.add(h)
        mh = minhash(text, self.num_perm)
        if mh is None:
            return True
        if self.lsh.query(mh):
            self.near_drops += 1
            return False
        self.lsh.insert(key, mh)
        return True
