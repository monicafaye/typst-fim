from pathlib import Path
import shutil

import pytest

from eval.metrics import check_gate, edit_similarity, exact_match, levenshtein, score_predictions, splice_and_compile


def test_exact_match_and_similarity():
    assert exact_match("abc", "abc")
    assert not exact_match("abc", "abd")
    assert levenshtein("", "abc") == 3
    assert levenshtein("kitten", "sitting") == 3
    assert edit_similarity("abc", "abc") == 1.0
    assert edit_similarity("", "") == 1.0
    assert edit_similarity("abcd", "abce") == 0.75


def test_check_gate():
    base = {"overall": {"compile_rate": 0.40, "exact_match": 0.10}}
    prior = {"overall": {"compile_rate": 0.55, "exact_match": 0.15}}
    good = {"overall": {"compile_rate": 0.60, "exact_match": 0.16}}
    weak_em = {"overall": {"compile_rate": 0.60, "exact_match": 0.12}}
    behind_prior = {"overall": {"compile_rate": 0.52, "exact_match": 0.18}}

    assert check_gate({"base": base, "prior": prior, "tuned": good})["passed"] is True
    assert check_gate({"base": base, "prior": prior, "tuned": weak_em})["passed"] is False
    assert check_gate({"base": base, "prior": prior, "tuned": behind_prior})["passed"] is False
    assert check_gate({"base": base, "tuned": behind_prior}, prior_key=None)["passed"] is True


@pytest.mark.skipif(shutil.which("typst") is None, reason="typst CLI required")
def test_splice_and_compile_detects_good_and_bad_completions(tmp_path):
    root = tmp_path / "pkg"
    root.mkdir()
    doc = "= Heading\n#let x = 1 + 2\n#x\n"
    f = root / "main.typ"
    f.write_text(doc, encoding="utf-8")

    start = doc.index("1 + 2")
    end = start + len("1 + 2")
    case = {
        "case_id": "test-0001",
        "category": "line",
        "path": "pkg/main.typ",
        "root": "pkg",
        "start": start,
        "end": end,
        "middle": "1 + 2",
    }

    ok, err = splice_and_compile(case, "3 + 4", tmp_path)
    assert ok and err is None

    bad_ok, bad_err = splice_and_compile(case, "1 + (", tmp_path)
    assert not bad_ok and bad_err

    res = score_predictions([case], {"test-0001": "1 + 2"}, tmp_path, workers=1)
    assert res["overall"]["compile_rate"] == 1.0
    assert res["overall"]["non_empty_rate"] == 1.0
    assert res["overall"]["non_empty_compile_rate"] == 1.0
    assert res["overall"]["exact_match"] == 1.0

    empty_res = score_predictions([case], {"test-0001": ""}, tmp_path, workers=1)
    assert empty_res["overall"]["non_empty_rate"] == 0.0
    assert empty_res["overall"]["non_empty_compile_rate"] == 0.0
    assert empty_res["overall"]["exact_match"] == 0.0
