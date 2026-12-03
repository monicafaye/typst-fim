"""License allowlist and name normalization."""

from __future__ import annotations

ALLOW = frozenset(
    {
        "MIT",
        "MIT-0",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "0BSD",
        "Unlicense",
        "CC0-1.0",
    }
)

# GitHub license names, as recorded in TechxGenus/Typst-Train, mapped to SPDX ids.
GITHUB_NAMES = {
    "MIT License": "MIT",
    "Apache License 2.0": "Apache-2.0",
    "The Unlicense": "Unlicense",
    "Creative Commons Zero v1.0 Universal": "CC0-1.0",
    "MIT No Attribution": "MIT-0",
    'BSD 3-Clause "New" or "Revised" License': "BSD-3-Clause",
    'BSD 2-Clause "Simplified" License': "BSD-2-Clause",
    "ISC License": "ISC",
    "BSD Zero Clause License": "0BSD",
}


def _tokenize_spdx(expr: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
        elif ch in "()":
            tokens.append(ch)
            i += 1
        else:
            j = i
            while j < n and not expr[j].isspace() and expr[j] not in "()":
                j += 1
            tokens.append(expr[i:j])
            i = j
    return tokens


def allowed(expr: str) -> bool:
    """Return True if an SPDX expression can be satisfied with allowlisted licenses.

    Parses parenthesized AND / OR boolean expressions with standard precedence
    (AND binds tighter than OR). Exceptions (WITH), malformed expressions, and
    unknown identifiers are rejected.
    """
    tokens = _tokenize_spdx(expr)
    if not tokens:
        return False

    pos = 0

    def parse_or() -> bool | None:
        nonlocal pos
        val = parse_and()
        if val is None:
            return None
        while pos < len(tokens) and tokens[pos] == "OR":
            pos += 1
            rhs = parse_and()
            if rhs is None:
                return None
            val = val or rhs
        return val

    def parse_and() -> bool | None:
        nonlocal pos
        val = parse_atom()
        if val is None:
            return None
        while pos < len(tokens) and tokens[pos] == "AND":
            pos += 1
            rhs = parse_atom()
            if rhs is None:
                return None
            val = val and rhs
        return val

    def parse_atom() -> bool | None:
        nonlocal pos
        if pos >= len(tokens):
            return None
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            val = parse_or()
            if val is None or pos >= len(tokens) or tokens[pos] != ")":
                return None
            pos += 1
            return val
        if tok in (")", "AND", "OR", "WITH"):
            return None
        pos += 1
        # Reject license exceptions such as "Apache-2.0 WITH LLVM-exception".
        if pos < len(tokens) and tokens[pos] == "WITH":
            pos += 1
            if pos >= len(tokens) or tokens[pos] in ("(", ")", "AND", "OR", "WITH"):
                return None
            pos += 1
            return False
        return tok in ALLOW

    result = parse_or()
    if result is None or pos != len(tokens):
        return False
    return result


def normalize_github_license(name: str) -> str | None:
    """Map a GitHub license name to an allowlisted SPDX id, or None."""
    spdx = GITHUB_NAMES.get(name)
    return spdx if spdx in ALLOW else None
