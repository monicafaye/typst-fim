"""Evaluation metrics and go/no-go gate checks for typst-fim."""

from __future__ import annotations

import collections
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TIMEOUT_S = 30


def exact_match(pred: str, ref: str) -> bool:
    """Return True when the predicted middle matches the reference span exactly."""
    return pred == ref


def levenshtein(a: str, b: str) -> int:
    """Compute character-level Levenshtein edit distance in O(min(len(a), len(b))) space."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def edit_similarity(pred: str, ref: str) -> float:
    """Normalized Levenshtein similarity in [0.0, 1.0]."""
    denom = max(len(pred), len(ref))
    if denom == 0:
        return 1.0
    return 1.0 - (levenshtein(pred, ref) / denom)


def splice_and_compile(
    case: dict,
    completion: str,
    base_dir: Path,
    timeout_s: int = TIMEOUT_S,
) -> tuple[bool, str | None]:
    """Splice `completion` into a temporary copy of `case`'s source tree and run `typst compile`.

    Copying the `root` directory keeps parallel workers thread-safe and avoids mutating data/.
    """
    src_root = (base_dir / case["root"]).resolve()
    src_file = (base_dir / case["path"]).resolve()
    rel_file = src_file.relative_to(src_root)
    orig_text = src_file.read_text(encoding="utf-8")
    spliced = orig_text[: case["start"]] + completion + orig_text[case["end"] :]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        tmp_root = tmp_path / "root"
        shutil.copytree(src_root, tmp_root, ignore=shutil.ignore_patterns(".git"))
        target = tmp_root / rel_file
        target.write_text(spliced, encoding="utf-8")
        out_pdf = tmp_path / "out.pdf"
        cmd = [
            "typst",
            "compile",
            "--format",
            "pdf",
            "--root",
            str(tmp_root),
            str(target),
            str(out_pdf),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            if proc.returncode == 0:
                return True, None
            return False, proc.stderr[-400:]
        except subprocess.TimeoutExpired:
            return False, "timeout"


def _eval_one(args: tuple[dict, str, Path, int]) -> dict:
    case, pred, base_dir, timeout_s = args
    ref = case["middle"]
    em = exact_match(pred, ref)
    sim = edit_similarity(pred, ref)
    compiles, err = splice_and_compile(case, pred, base_dir, timeout_s=timeout_s)
    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "non_empty": bool(pred.strip()),
        "compiles": compiles,
        "exact_match": em,
        "edit_similarity": sim,
        "error": err,
    }


def _aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "compile_rate": 0.0,
            "non_empty_rate": 0.0,
            "non_empty_compile_rate": 0.0,
            "exact_match": 0.0,
            "edit_similarity": 0.0,
        }
    non_empty = [r for r in rows if r.get("non_empty", True)]
    ne_compile = round(sum(r["compiles"] for r in non_empty) / len(non_empty), 4) if non_empty else 0.0
    return {
        "n": n,
        "compile_rate": round(sum(r["compiles"] for r in rows) / n, 4),
        "non_empty_rate": round(len(non_empty) / n, 4),
        "non_empty_compile_rate": ne_compile,
        "exact_match": round(sum(r["exact_match"] for r in rows) / n, 4),
        "edit_similarity": round(sum(r["edit_similarity"] for r in rows) / n, 4),
    }


def score_predictions(
    cases: list[dict],
    predictions: dict[str, str],
    base_dir: Path,
    workers: int = 8,
    timeout_s: int = TIMEOUT_S,
) -> dict:
    """Evaluate predictions keyed by `case_id` across all metrics and categories."""
    tasks = [(c, predictions.get(c["case_id"], ""), base_dir, timeout_s) for c in cases]
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(_eval_one, tasks))

    by_cat: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    return {
        "overall": _aggregate(rows),
        "by_category": {cat: _aggregate(cat_rows) for cat, cat_rows in sorted(by_cat.items())},
        "cases": rows,
    }


def check_gate(
    results_by_model: dict[str, dict],
    tuned_key: str = "tuned",
    base_key: str = "base",
    prior_key: str | None = "prior",
    min_compile_gain: float = 0.10,
    min_em_gain: float = 0.05,
) -> dict:
    """Apply the plan's go/no-go gate against base and optional prior-art scores."""
    tuned = results_by_model[tuned_key]["overall"]
    base = results_by_model[base_key]["overall"]
    compile_gain = round(tuned["compile_rate"] - base["compile_rate"], 4)
    em_gain = round(tuned["exact_match"] - base["exact_match"], 4)

    checks = {
        "compile_gain_over_base": compile_gain >= min_compile_gain,
        "exact_match_gain_over_base": em_gain >= min_em_gain,
    }
    if prior_key and prior_key in results_by_model:
        prior = results_by_model[prior_key]["overall"]
        checks["not_worse_than_prior_compile"] = tuned["compile_rate"] >= prior["compile_rate"]

    return {
        "passed": all(checks.values()),
        "checks": checks,
        "compile_gain_over_base": compile_gain,
        "exact_match_gain_over_base": em_gain,
    }
