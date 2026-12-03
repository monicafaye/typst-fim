"""Eval case construction from held-out files."""

from __future__ import annotations

import random

from .fim import split_context
from .spans import Analysis, pick_span

CATEGORIES = ("line", "multiline", "math", "set_show", "code_block", "call_args", "markup")
MIN_MIDDLE = 3
MAX_PER_GROUP = 5


def cases_for_file(text: str, file_id: str, rng: random.Random) -> list[dict]:
    """At most one case per category for one file."""
    analysis = Analysis(text)
    out = []
    for cat in CATEGORIES:
        span = pick_span(text, rng, cat, analysis)
        if span is None or span.end - span.start < MIN_MIDDLE:
            continue
        prefix, middle, suffix = split_context(text, span)
        out.append(
            {
                "file_id": file_id,
                "category": cat,
                "start": span.start,
                "end": span.end,
                "prefix": prefix,
                "middle": middle,
                "suffix": suffix,
            }
        )
    return out


def select_cases(per_file: list[tuple[str, str, list[dict]]], per_category: int, seed: int) -> list[dict]:
    """Pick up to `per_category` cases per category.

    `per_file` holds (file_id, group, cases). A file gives at most one case per category and
    a group at most MAX_PER_GROUP, so a few large packages cannot dominate.
    """
    rng = random.Random(seed)
    pool: dict[str, list[tuple[str, dict]]] = {c: [] for c in CATEGORIES}
    for _file_id, group, cases in per_file:
        for case in cases:
            pool[case["category"]].append((group, case))
    selected = []
    for cat in CATEGORIES:
        items = pool[cat]
        rng.shuffle(items)
        per_group: dict[str, int] = {}
        taken = 0
        for group, case in items:
            if taken >= per_category:
                break
            if per_group.get(group, 0) >= MAX_PER_GROUP:
                continue
            per_group[group] = per_group.get(group, 0) + 1
            taken += 1
            selected.append(case)
    for i, case in enumerate(selected):
        case["case_id"] = f"{case['category']}-{i:04d}"
    return selected
