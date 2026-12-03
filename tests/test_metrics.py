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


class _FakeTokenizer:
    def __init__(self, vocab: dict[str, int], eos_token_id: int, unk_token_id: int = 0):
        self.vocab = vocab
        self.inv = {v: k for k, v in vocab.items()}
        self.eos_token_id = eos_token_id
        self.unk_token_id = unk_token_id
        self.specials = {k for k in vocab if k.startswith("<|") or k.startswith("<fim_")}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab.get(tok, self.unk_token_id)

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self.inv.get(tid, "<unk>")

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        parts = []
        for i in ids:
            s = self.inv[i]
            if skip_special_tokens and s in self.specials:
                continue
            parts.append(s)
        return "".join(parts)


def test_run_eval_stop_tokens_truncate_before_skip_special():
    from eval.run_eval import decode_and_clean, resolve_eos_token_ids

    tok = _FakeTokenizer(
        {
            "<unk>": 0,
            "1 + 2": 1,
            "\nnext": 2,
            "trailing": 3,
            "<|endoftext|>": 100,
            "<|file_sep|>": 101,
            "<|fim_pad|>": 102,
        },
        eos_token_id=100,
    )
    eos_ids = resolve_eos_token_ids(tok, "qwen")
    assert eos_ids == [100, 101, 102]

    # Tokens after <|file_sep|> must be discarded even though skip_special_tokens=True.
    out = decode_and_clean(tok, [1, 101, 3], set(eos_ids), "code_block")
    assert out == "1 + 2"

    # Single-line categories still stop at newline.
    line_out = decode_and_clean(tok, [1, 2, 3], set(eos_ids), "line")
    assert line_out == "1 + 2"


def test_train_config_resolution():
    from train.train import resolve_batch_config, resolve_precision

    assert resolve_precision(None, {"precision": "4bit"}, native_bf16=True) == (True, True)
    assert resolve_precision(None, {"precision": "fp16"}, native_bf16=True) == (False, False)
    assert resolve_precision("bf16", {"precision": "4bit"}, native_bf16=False) == (False, True)
    assert resolve_precision(None, {"precision": "auto"}, native_bf16=False) == (False, False)
    assert resolve_precision(None, {"precision": "auto"}, native_bf16=True) == (False, True)

    assert resolve_batch_config({"effective_batch": 32, "per_device_batch": "auto"}, vram_gb=14.6) == (2, 16, True)
    assert resolve_batch_config({"effective_batch": 32, "per_device_batch": "auto"}, vram_gb=24.0) == (4, 8, True)
    assert resolve_batch_config({"effective_batch": 32, "per_device_batch": "auto"}, vram_gb=40.0) == (8, 4, False)
    assert resolve_batch_config({"effective_batch": 32, "per_device_batch": 4}, vram_gb=14.6) == (4, 8, True)
    assert resolve_batch_config({"per_device_batch": 4, "grad_accum": 8}, vram_gb=14.6) == (4, 8, True)


def test_audit_eval_stats_and_splits():
    from eval.audit_eval import (
        audit_manifest_splits,
        cluster_bootstrap_ci,
        compare_models,
        mcnemar_exact_p,
        vacuous_breakdown,
    )

    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(10, 0) == pytest.approx(2 / (2**10))

    ci = cluster_bootstrap_ci([[1.0, 1.0], [1.0], [0.5, 0.5]], resamples=500, seed=0)
    assert 0.5 <= ci[0] <= ci[1] <= 1.0

    manifest = [
        {"id": "f1", "source": "packages", "group": "packages/a", "repository": "https://github.com/u1/a", "split_key": "github.com/u1/a", "split": "train"},
        {"id": "f2", "source": "packages", "group": "packages/b", "repository": "https://github.com/u1/b", "split_key": "github.com/u1/b", "split": "eval"},
    ]
    cases = [{"case_id": "line-0000", "file_id": "f2", "category": "line", "middle": "abc"}]
    audit = audit_manifest_splits(manifest, cases)
    assert audit["cross_split_key_overlaps"] == 0
    assert audit["eval_cases_unique_split_keys"] == 1
    assert audit["eval_owners"] == 1
    assert audit["eval_owners_also_in_train"] == 1

    empty_rows = [
        {"case_id": "c1", "category": "line", "non_empty": False, "compiles": True, "exact_match": False, "edit_similarity": 0.0},
        {"case_id": "c2", "category": "line", "non_empty": False, "compiles": False, "exact_match": False, "edit_similarity": 0.0},
    ]
    cand_rows = [
        {"case_id": "c1", "category": "line", "non_empty": True, "compiles": True, "exact_match": True, "edit_similarity": 1.0},
        {"case_id": "c2", "category": "line", "non_empty": True, "compiles": True, "exact_match": True, "edit_similarity": 1.0},
    ]
    ref_rows = [
        {"case_id": "c1", "category": "line", "non_empty": True, "compiles": True, "exact_match": False, "edit_similarity": 0.5},
        {"case_id": "c2", "category": "line", "non_empty": True, "compiles": False, "exact_match": False, "edit_similarity": 0.0},
    ]
    vb = vacuous_breakdown({"cand": cand_rows, "ref": ref_rows}, empty_rows)
    assert vb["vacuous_cases"] == 1 and vb["non_vacuous_cases"] == 1
    assert vb["models"]["cand"]["non_vacuous"]["compile_rate"] == 1.0
    assert vb["models"]["ref"]["non_vacuous"]["compile_rate"] == 0.0

    cmp = compare_models(cand_rows, ref_rows, {"c1": "k1", "c2": "k2"}, resamples=200, seed=0)
    assert cmp["compile_rate"]["delta"] == 0.5
    assert cmp["compile_rate"]["wins"] == 1 and cmp["compile_rate"]["losses"] == 0
    assert len(cmp["compile_rate"]["cluster_ci95"]) == 2
