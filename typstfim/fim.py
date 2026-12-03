"""Fill-in-the-middle example construction (PSM layout, Qwen2.5-Coder tokens)."""

from __future__ import annotations

import random

from .spans import Analysis, Span, sample_span

FIM_PREFIX = "<|fim_prefix|>"
FIM_SUFFIX = "<|fim_suffix|>"
FIM_MIDDLE = "<|fim_middle|>"
EOT = "<|endoftext|>"

MAX_PREFIX = 4_000  # characters, roughly 1,300 tokens
MAX_SUFFIX = 2_000
PLAIN_WINDOW = 6_000


def trim_prefix(prefix: str, limit: int = MAX_PREFIX) -> str:
    """Keep the last `limit` characters, starting at a line boundary when possible."""
    if len(prefix) <= limit:
        return prefix
    cut = prefix[-limit:]
    nl = cut.find("\n")
    return cut[nl + 1 :] if 0 <= nl < len(cut) - 1 else cut


def trim_suffix(suffix: str, limit: int = MAX_SUFFIX) -> str:
    """Keep the first `limit` characters, ending at a line boundary when possible."""
    if len(suffix) <= limit:
        return suffix
    cut = suffix[:limit]
    nl = cut.rfind("\n")
    return cut[:nl] if nl > 0 else cut


def split_context(text: str, span: Span) -> tuple[str, str, str]:
    prefix = trim_prefix(text[: span.start])
    suffix = trim_suffix(text[span.end :])
    return prefix, text[span.start : span.end], suffix


def to_prompt_completion(prefix: str, middle: str, suffix: str) -> tuple[str, str]:
    """Return (prompt, completion). Loss applies to the completion only."""
    prompt = f"{FIM_PREFIX}{prefix}{FIM_SUFFIX}{suffix}{FIM_MIDDLE}"
    return prompt, middle + EOT


def splice(text: str, start: int, end: int, completion: str) -> str:
    return text[:start] + completion + text[end:]


def build_examples(
    text: str,
    file_id: str,
    seed: int | str = 0,
    max_examples: int = 20,
    fim_rate: float = 0.9,
) -> tuple[list[dict], list[dict]]:
    """Return (fim_examples, plain_examples) for one file.

    The number of cuts grows with file size, capped at `max_examples`.
    """
    rng = random.Random(f"{seed}:{file_id}")
    analysis = Analysis(text)
    cuts = max(1, min(max_examples, len(text) // 800))
    fim: list[dict] = []
    plain: list[dict] = []
    for k in range(cuts):
        ex_id = f"{file_id}:{k}"
        if rng.random() < fim_rate:
            span = sample_span(text, rng, analysis)
            if span is None:
                continue
            prefix, middle, suffix = split_context(text, span)
            prompt, completion = to_prompt_completion(prefix, middle, suffix)
            fim.append(
                {
                    "id": ex_id,
                    "kind": span.kind,
                    "prompt": prompt,
                    "completion": completion,
                }
            )
        else:
            starts = [s for s, _ in analysis.lines()]
            s = rng.choice(starts)
            chunk = text[s : s + PLAIN_WINDOW]
            nl = chunk.rfind("\n")
            if len(chunk) == PLAIN_WINDOW and nl > 0:
                chunk = chunk[:nl]
            if chunk.strip():
                plain.append({"id": ex_id, "kind": "plain", "text": chunk})
    return fim, plain
