"""Span selection for fill-in-the-middle examples and eval cases.

The scanner is a heuristic, not a Typst parser. It skips comments, raw blocks, and strings,
tracks brackets, and records a few constructs worth completing. Files in the dataset already
compile, so their brackets balance and the heuristics rarely misfire.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

MAX_MIDDLE = 600
MAX_STRING = 2_000
MAX_RAW = 2_000
RANDOM_SPAN_MAX = 200

CONSTRUCT_KINDS = ("math", "set_show", "code_block", "call_args", "markup")
ALL_KINDS = ("random", "line", "multiline") + CONSTRUCT_KINDS

_HEADING = re.compile(r"^=+[ \t]+\S", re.M)
_RULE = re.compile(r"^[ \t]*#(set|show)\b", re.M)
_OPEN = "([{"
_CLOSE = {")": "(", "]": "[", "}": "{"}


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str


def _valid(text: str, start: int, end: int) -> bool:
    return 0 <= start < end <= len(text) and end - start <= MAX_MIDDLE and bool(text[start:end].strip())


class Analysis:
    """Constructs found in one file. Each list holds (start, end) pairs of inner text."""

    def __init__(self, text: str):
        self.text = text
        self.math: list[tuple[int, int]] = []
        self.code_blocks: list[tuple[int, int]] = []
        self.calls: list[tuple[int, int]] = []
        self.rules: list[tuple[int, int]] = []
        self.headings: list[tuple[int, int]] = []
        self._line_starts = [0] + [m.end() for m in re.finditer("\n", text)]
        self._scan()
        self._scan_lines()

    # -- scanning ---------------------------------------------------------------------

    def _line_prefix_is_directive(self, i: int) -> bool:
        ls = self.text.rfind("\n", 0, i) + 1
        return self.text[ls:i].lstrip().startswith("#")

    def _scan(self) -> None:
        t = self.text
        n = len(t)
        i = 0
        stack: list[tuple[str, int, bool]] = []  # (char, index, call_like)
        in_math = False
        math_start = -1
        while i < n:
            c = t[i]
            if c == "/" and i + 1 < n:
                if t[i + 1] == "/":
                    j = t.find("\n", i)
                    i = n if j < 0 else j
                    continue
                if t[i + 1] == "*":
                    depth, j = 1, i + 2
                    while j < n and depth:
                        if t.startswith("/*", j):
                            depth += 1
                            j += 2
                        elif t.startswith("*/", j):
                            depth -= 1
                            j += 2
                        else:
                            j += 1
                    i = j
                    continue
            if c == "\\":
                i += 2
                continue
            if c == "`":
                k = i
                while k < n and t[k] == "`":
                    k += 1
                fence = t[i:k]
                end = t.find(fence, k, k + MAX_RAW)
                i = end + len(fence) if end >= 0 else k
                continue
            if c == "$":
                if in_math:
                    if _valid(t, math_start + 1, i):
                        self.math.append((math_start + 1, i))
                    in_math = False
                else:
                    in_math = True
                    math_start = i
                i += 1
                continue
            if in_math:
                i += 1
                continue
            if c == '"' and ((stack and stack[-1][0] in "({") or self._line_prefix_is_directive(i)):
                j = i + 1
                found = False
                while j < n and j - i < MAX_STRING:
                    if t[j] == "\\":
                        j += 2
                    elif t[j] == '"':
                        found = True
                        break
                    else:
                        j += 1
                i = j + 1 if found else i + 1
                continue
            if c in _OPEN:
                call_like = c == "(" and i > 0 and (t[i - 1].isalnum() or t[i - 1] in "_-.")
                stack.append((c, i, call_like))
            elif c in _CLOSE:
                want = _CLOSE[c]
                for depth in range(len(stack) - 1, -1, -1):
                    if stack[depth][0] == want:
                        _, start, call_like = stack[depth]
                        del stack[depth:]
                        if want == "{" and _valid(t, start + 1, i):
                            self.code_blocks.append((start + 1, i))
                        elif want == "(" and call_like and _valid(t, start + 1, i):
                            self.calls.append((start + 1, i))
                        break
            i += 1

    def _rule_end(self, start: int) -> int | None:
        t = self.text
        depth = 0
        j = start
        while j < len(t):
            ch = t[j]
            if ch in _OPEN:
                depth += 1
            elif ch in _CLOSE:
                depth -= 1
            elif ch == "\n" and depth <= 0:
                break
            j += 1
            if j - start > MAX_MIDDLE:
                return None
        return j if depth == 0 else None

    def _scan_lines(self) -> None:
        t = self.text
        for m in _HEADING.finditer(t):
            end = t.find("\n", m.start())
            end = len(t) if end < 0 else end
            if _valid(t, m.start(), end):
                self.headings.append((m.start(), end))
        for m in _RULE.finditer(t):
            start = t.index("#", m.start())
            end = self._rule_end(start)
            if end is not None and _valid(t, start, end):
                self.rules.append((start, end))

    # -- candidates -------------------------------------------------------------------

    def candidates(self, kind: str) -> list[tuple[int, int]]:
        return {
            "math": self.math,
            "code_block": self.code_blocks,
            "call_args": self.calls,
            "set_show": self.rules,
            "markup": self.headings,
        }[kind]

    def lines(self) -> list[tuple[int, int]]:
        """(start, end) of each line, end excluding the newline."""
        t = self.text
        out = []
        for s in self._line_starts:
            e = t.find("\n", s)
            out.append((s, len(t) if e < 0 else e))
        return out


def _random_span(text: str, rng: random.Random) -> Span | None:
    n = len(text)
    if n < 20:
        return None
    for _ in range(8):
        start = rng.randint(10, n - 1)
        length = rng.randint(1, RANDOM_SPAN_MAX)
        end = min(n, start + length)
        if text[start:end].strip():
            return Span(start, end, "random")
    return None


def _line_span(an: Analysis, rng: random.Random) -> Span | None:
    t = an.text
    lines = [(s, e) for s, e in an.lines() if len(t[s:e].strip()) >= 8]
    if not lines:
        return None
    for _ in range(8):
        s, e = rng.choice(lines)
        indent = len(t[s:e]) - len(t[s:e].lstrip())
        lo, hi = s + indent + 1, e - 2
        if hi < lo:
            continue
        cursor = rng.randint(lo, hi)
        if _valid(t, cursor, e):
            return Span(cursor, e, "line")
    return None


def _multiline_span(an: Analysis, rng: random.Random) -> Span | None:
    t = an.text
    lines = an.lines()
    for _ in range(8):
        k = rng.randint(2, 3)
        if len(lines) < k:
            return None
        i = rng.randint(0, len(lines) - k)
        block = lines[i : i + k]
        start = block[0][0] + (len(t[block[0][0] : block[0][1]]) - len(t[block[0][0] : block[0][1]].lstrip()))
        end = block[-1][1]
        nonblank = sum(bool(t[s:e].strip()) for s, e in block)
        if nonblank >= 2 and _valid(t, start, end):
            return Span(start, end, "multiline")
    return None


def pick_span(text: str, rng: random.Random, kind: str, analysis: Analysis | None = None) -> Span | None:
    """Pick one span of the given kind, or None if the file has no candidate."""
    if kind == "random":
        return _random_span(text, rng)
    an = analysis or Analysis(text)
    if kind == "line":
        return _line_span(an, rng)
    if kind == "multiline":
        return _multiline_span(an, rng)
    cands = an.candidates(kind)
    if not cands:
        return None
    s, e = rng.choice(cands)
    return Span(s, e, kind)


def sample_span(text: str, rng: random.Random, analysis: Analysis | None = None) -> Span | None:
    """Training mix: 40% random, 30% line-aligned, 30% construct-aligned."""
    an = analysis or Analysis(text)
    r = rng.random()
    span = None
    if r < 0.4:
        span = pick_span(text, rng, "random", an)
    elif r < 0.7:
        span = pick_span(text, rng, "line" if rng.random() < 0.5 else "multiline", an)
    else:
        kinds = [k for k in CONSTRUCT_KINDS if an.candidates(k)]
        if kinds:
            span = pick_span(text, rng, rng.choice(kinds), an)
    return span or pick_span(text, rng, "line", an) or pick_span(text, rng, "random", an)
