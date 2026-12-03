import json
import random

import pytest

from typstfim import evalcases, fim, spans
from typstfim.dedup import Deduper
from typstfim.licenses import allowed, normalize_github_license
from typstfim.quality import quality_ok
from typstfim.split import assign_split, canonical_group, normalize_repo_url

DOC = '''// A sample document.
#set page(width: 10cm, margin: (x: 1cm, y: 2cm))
#set text(font: "Libertinus Serif", size: 11pt)
#show heading: it => block(it.body)

= Introduction

The energy is $E = m c^2$ and the sum is $ sum_(i=1)^n i = (n (n + 1)) / 2 $.
See `raw (text` and "quoted ( text" here.

#let double(x) = {
  let y = x * 2
  return y
}

== Results

#figure(
  table(columns: 2, [A], [B], [1], [2]),
  caption: [A table with (parens) inside],
)

/* block (comment */
#double(21) and #lorem(30)
'''


def test_license_allowlist():
    assert allowed("MIT")
    assert allowed("MIT-0")
    assert allowed("MIT OR Apache-2.0")
    assert allowed("MIT AND MIT-0")
    assert allowed("(MIT OR GPL-3.0-only)")
    assert allowed("(MIT OR Apache-2.0) AND MIT-0")
    assert allowed("(GPL-3.0-only AND MIT) OR Apache-2.0")
    assert not allowed("GPL-3.0-only AND (MIT OR Apache-2.0)")
    assert not allowed("(MIT OR Apache-2.0) AND GPL-3.0-only")
    assert not allowed("GPL-3.0-or-later")
    assert not allowed("EUPL-1.2 AND MIT-0")
    assert not allowed("LPPL-1.3c")
    assert not allowed("Apache-2.0 WITH LLVM-exception")
    assert not allowed("(MIT")
    assert not allowed("MIT)")
    assert not allowed("")


def test_github_license_names():
    assert normalize_github_license("MIT License") == "MIT"
    assert normalize_github_license("Apache License 2.0") == "Apache-2.0"
    assert normalize_github_license("") is None
    assert normalize_github_license("Other") is None
    assert normalize_github_license("Creative Commons Attribution Share Alike 4.0 International") is None
    assert normalize_github_license("LaTeX Project Public License v1.3c") is None


def test_quality_filter():
    assert quality_ok(DOC) == (True, "ok")
    assert quality_ok("short")[1] == "too_short"
    assert quality_ok("a" * 300_000)[1] == "too_long"
    assert quality_ok("x" * 2_500 + "\n" + "y" * 50)[1] == "long_line"
    assert quality_ok(DOC + "<|fim_prefix|>")[1] == "reserved_token"
    assert quality_ok("-=-=-=-=-=\n" * 30)[1] == "low_alnum"
    assert quality_ok("0123456789\n" * 30)[1] == "mostly_digits"


@pytest.mark.parametrize("seed", range(40))
def test_spans_are_well_formed(seed):
    rng = random.Random(seed)
    an = spans.Analysis(DOC)
    for kind in spans.ALL_KINDS:
        sp = spans.pick_span(DOC, rng, kind, an)
        if sp is None:
            continue
        mid = DOC[sp.start : sp.end]
        assert mid.strip(), kind
        assert len(mid) <= max(spans.MAX_MIDDLE, spans.RANDOM_SPAN_MAX)
        if kind == "math":
            assert DOC[sp.start - 1] == "$" and DOC[sp.end] == "$"
        elif kind == "call_args":
            assert DOC[sp.start - 1] == "(" and DOC[sp.end] == ")"
            assert DOC[sp.start - 2].isalnum() or DOC[sp.start - 2] in "_-."
        elif kind == "code_block":
            assert DOC[sp.start - 1] == "{" and DOC[sp.end] == "}"
        elif kind == "set_show":
            assert mid.startswith(("#set", "#show"))
        elif kind == "markup":
            assert mid.startswith("=")
            assert "\n" not in mid
        elif kind == "line":
            assert "\n" not in mid
            assert sp.end == len(DOC) or DOC[sp.end] == "\n"
        elif kind == "multiline":
            assert 1 <= mid.count("\n") <= 2


def test_analysis_finds_expected_constructs():
    an = spans.Analysis(DOC)
    maths = [DOC[s:e] for s, e in an.math]
    assert "E = m c^2" in maths
    rules = [DOC[s:e] for s, e in an.rules]
    assert any(r.startswith("#set page(width: 10cm") for r in rules)
    assert any(r.startswith("#show heading") for r in rules)
    headings = [DOC[s:e] for s, e in an.headings]
    assert headings == ["= Introduction", "== Results"]
    blocks = [DOC[s:e] for s, e in an.code_blocks]
    assert any("let y = x * 2" in b for b in blocks)


def test_brackets_inside_strings_comments_and_raw_are_ignored():
    text = 'x\n#f("a ) b", /* ) */ [c])\n// ) not a close\n`) raw`\n#g(1)\n'
    an = spans.Analysis(text)
    calls = [text[s:e] for s, e in an.calls]
    assert '"a ) b", /* ) */ [c]' in calls
    assert "1" in calls


def test_trim_context():
    long = "line\n" * 2_000
    p = fim.trim_prefix(long)
    assert len(p) <= fim.MAX_PREFIX and p.startswith("line\n")
    s = fim.trim_suffix(long)
    assert len(s) <= fim.MAX_SUFFIX and s.endswith("line")
    assert fim.trim_prefix("short") == "short"
    assert fim.trim_suffix("short") == "short"


@pytest.mark.parametrize("seed", range(20))
def test_split_context_round_trip_without_trimming(seed):
    rng = random.Random(seed)
    sp = spans.sample_span(DOC, rng)
    assert sp is not None
    prefix, middle, suffix = fim.split_context(DOC, sp)
    assert prefix + middle + suffix == DOC
    assert fim.splice(DOC, sp.start, sp.end, middle) == DOC


def test_prompt_completion_format():
    prompt, completion = fim.to_prompt_completion("AB", "mid", "CD")
    assert prompt == "<|fim_prefix|>AB<|fim_suffix|>CD<|fim_middle|>"
    assert completion == "mid<|endoftext|>"


def test_build_examples_is_deterministic_and_bounded():
    big = DOC * 60
    a = fim.build_examples(big, "f1", seed=3)
    b = fim.build_examples(big, "f1", seed=3)
    c = fim.build_examples(big, "f1", seed=4)
    assert a == b
    assert a != c
    fim_ex, plain_ex = a
    assert 0 < len(fim_ex) + len(plain_ex) <= 20
    for ex in fim_ex:
        assert ex["prompt"].startswith("<|fim_prefix|>") and ex["prompt"].endswith("<|fim_middle|>")
        assert ex["completion"].endswith("<|endoftext|>")
        assert len(ex["completion"]) > len("<|endoftext|>")
    for ex in plain_ex:
        assert ex["text"].strip()


def test_build_examples_fim_rate():
    big = DOC * 60
    n_fim = n_plain = 0
    for i in range(200):
        f, p = fim.build_examples(big, f"file{i}", seed=0, max_examples=10)
        n_fim += len(f)
        n_plain += len(p)
    assert 0.8 < n_fim / (n_fim + n_plain) < 0.97


def test_split_assignment():
    assert assign_split("packages/cetz") == assign_split("packages/cetz")
    assert normalize_repo_url("https://github.com/jbirnick/typst-rich-counters.git/") == "github.com/jbirnick/typst-rich-counters"
    assert normalize_repo_url("https://github.com/daskol/typst-templates/tree/main/neurips") == "github.com/daskol/typst-templates"
    assert canonical_group("packages/rich-counters", repository="https://github.com/jbirnick/typst-rich-counters") == (
        "github.com/jbirnick/typst-rich-counters"
    )
    assert assign_split("packages/rich-counters", repository="https://github.com/jbirnick/typst-rich-counters") == assign_split(
        "https://github.com/jbirnick/typst-rich-counters"
    )
    assert assign_split("packages/bloated-neurips", repository="https://github.com/daskol/typst-templates") == assign_split(
        "packages/clear-iclr", repository="https://github.com/daskol/typst-templates"
    )
    assert canonical_group("https://github.com/alice/resume") != canonical_group("https://github.com/bob/resume")
    counts = {"train": 0, "val": 0, "eval": 0}
    for i in range(10_000):
        counts[assign_split(f"group-{i}")] += 1
    assert 8_700 < counts["train"] < 9_300
    assert 300 < counts["val"] < 700
    assert 300 < counts["eval"] < 700


def test_dedup_drops_exact_and_near_duplicates():
    base = " ".join(f"word{i}" for i in range(400))
    near = base + " extra tail words here"
    other = " ".join(f"different{i}" for i in range(400))
    dd = Deduper(threshold=0.8)
    assert dd.add("a", base)
    assert not dd.add("b", base.replace(" ", "  "))  # whitespace-only change
    assert not dd.add("c", near)
    assert dd.add("d", other)
    assert dd.exact_drops == 1 and dd.near_drops == 1


def test_eval_cases_splice_back_to_original():
    rng = random.Random(0)
    cases = evalcases.cases_for_file(DOC, "f", rng)
    assert {c["category"] for c in cases} >= {"line", "math", "set_show", "markup"}
    for c in cases:
        assert fim.splice(DOC, c["start"], c["end"], c["middle"]) == DOC
        assert c["prefix"] + c["middle"] + c["suffix"] == DOC


def test_select_cases_caps_per_group_and_category():
    rng = random.Random(1)
    per_file = []
    for i in range(30):
        per_file.append((f"f{i}", "same-group", evalcases.cases_for_file(DOC, f"f{i}", rng)))
    for i in range(30):
        per_file.append((f"g{i}", f"group{i}", evalcases.cases_for_file(DOC, f"g{i}", rng)))
    cases = evalcases.select_cases(per_file, per_category=10, seed=0)
    for cat in evalcases.CATEGORIES:
        mine = [c for c in cases if c["category"] == cat]
        assert len(mine) <= 10
        same = [c for c in mine if c["file_id"].startswith("f")]
        assert len(same) <= evalcases.MAX_PER_GROUP
    assert len({c["case_id"] for c in cases}) == len(cases)
    json.dumps(cases)
