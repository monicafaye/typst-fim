"""File quality filter, adapted from the usual code-dataset heuristics.

Typst prose often puts a whole paragraph on one line, so the line-length limits are looser
than the ones used for programming languages.
"""

from __future__ import annotations

MIN_CHARS = 100
MAX_CHARS = 200_000
MAX_LINE = 2_000
MAX_AVG_LINE = 200
MIN_ALNUM_FRAC = 0.25
MAX_DIGIT_FRAC = 0.5
RESERVED = ("<|fim_", "<|endoftext|>", "<|file_sep|>", "<|repo_name|>")


def quality_ok(text: str) -> tuple[bool, str]:
    """Return (keep, reason). Reason is "ok" when kept."""
    n = len(text)
    if n < MIN_CHARS:
        return False, "too_short"
    if n > MAX_CHARS:
        return False, "too_long"
    if "\x00" in text:
        return False, "nul_byte"
    if any(tok in text for tok in RESERVED):
        return False, "reserved_token"
    lines = text.split("\n")
    longest = max(len(line) for line in lines)
    if longest > MAX_LINE:
        return False, "long_line"
    if n / len(lines) > MAX_AVG_LINE:
        return False, "long_avg_line"
    alnum = sum(c.isalnum() for c in text)
    if alnum / n < MIN_ALNUM_FRAC:
        return False, "low_alnum"
    digits = sum(c.isdigit() for c in text)
    if digits / n > MAX_DIGIT_FRAC:
        return False, "mostly_digits"
    return True, "ok"
