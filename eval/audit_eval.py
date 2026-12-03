#!/usr/bin/env python3
"""Audit dataset split integrity and compute paired evaluation statistics.

Verifies zero cross-split canonical repository overlap in `manifests/sources.jsonl`,
summarizes the vacuous versus non-vacuous evaluation subsets (where empty string `""`
compiles or fails), and computes both item-level and repository-cluster-bootstrapped
95% confidence intervals alongside two-sided exact McNemar p-values.

    uv run python eval/audit_eval.py \
      --baselines work/colab/eval_baselines_local_cases.json \
      --tuned-fp16 work/colab/v2/eval_tuned_cases.json \
      --tuned-q8 work/export/q8_preds.json \
      --tuned-q4 work/export/q4_preds.json \
      --output results/eval_audit.json
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import math
import pathlib
import random
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.metrics import _aggregate, score_predictions
from typstfim.split import canonical_group


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit split leakage and paired evaluation statistics.")
    p.add_argument("--manifest", type=pathlib.Path, default=ROOT / "manifests/sources.jsonl")
    p.add_argument("--cases", type=pathlib.Path, default=ROOT / "work/eval_cases.jsonl")
    p.add_argument("--base-dir", type=pathlib.Path, default=ROOT)
    p.add_argument(
        "--baselines",
        type=pathlib.Path,
        required=True,
        help="JSON file with per-case baseline results (mapping model -> list, or {'per_case': ...}).",
    )
    p.add_argument("--tuned-fp16", type=pathlib.Path, default=None, help="Per-case JSON for tuned fp16.")
    p.add_argument("--tuned-q8", type=pathlib.Path, default=None, help="Per-case JSON for tuned Q8_0 GGUF.")
    p.add_argument("--tuned-q4", type=pathlib.Path, default=None, help="Per-case JSON for tuned Q4_K_M GGUF.")
    p.add_argument("--resamples", type=int, default=5000, help="Bootstrap resamples.")
    p.add_argument("--seed", type=int, default=0, help="Random seed for bootstrap resampling.")
    p.add_argument(
        "--verify-ground-truth",
        action="store_true",
        help="Re-run typst compile on ground-truth spans instead of assuming 1.0.",
    )
    p.add_argument("--workers", type=int, default=8, help="Parallel typst compile workers if verifying ground truth.")
    p.add_argument("--output", type=pathlib.Path, default=ROOT / "results/eval_audit.json")
    return p.parse_args(argv)


def _owner_key(split_key: str) -> str | None:
    parts = split_key.split("/")
    if len(parts) >= 3 and "." in parts[0]:
        return f"{parts[0]}/{parts[1]}"
    return None


def mcnemar_exact_p(wins: int, losses: int) -> float:
    """Two-sided exact binomial McNemar p-value on discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    diffs: list[float],
    resamples: int = 5000,
    seed: int = 0,
) -> list[float]:
    """Item-level paired percentile 95% bootstrap confidence interval."""
    n = len(diffs)
    if n == 0:
        return [0.0, 0.0]
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo = means[int(0.025 * resamples)]
    hi = means[min(resamples - 1, int(0.975 * resamples))]
    return [round(lo, 4), round(hi, 4)]


def cluster_bootstrap_ci(
    cluster_diffs: list[list[float]],
    resamples: int = 5000,
    seed: int = 0,
) -> list[float]:
    """Cluster-level percentile 95% bootstrap CI resampling repository clusters with replacement."""
    c = len(cluster_diffs)
    if c == 0:
        return [0.0, 0.0]
    cluster_sums = [sum(vals) for vals in cluster_diffs]
    cluster_lens = [len(vals) for vals in cluster_diffs]
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        total_sum = 0.0
        total_n = 0
        for _ in range(c):
            idx = rng.randrange(c)
            total_sum += cluster_sums[idx]
            total_n += cluster_lens[idx]
        means.append(total_sum / total_n if total_n else 0.0)
    means.sort()
    lo = means[int(0.025 * resamples)]
    hi = means[min(resamples - 1, int(0.975 * resamples))]
    return [round(lo, 4), round(hi, 4)]


def audit_manifest_splits(
    manifest: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    ground_truth_compile_rate: float = 1.0,
) -> dict[str, Any]:
    """Verify canonical split keys, cross-split isolation, and evaluation cluster counts."""
    mismatches = 0
    splits_by_key: dict[str, set[str]] = collections.defaultdict(set)
    owners_by_split: dict[str, set[str]] = collections.defaultdict(set)
    tt_by_tail: dict[str, set[tuple[str, str]]] = collections.defaultdict(set)

    for rec in manifest:
        repo = rec.get("repository") or None
        expected = canonical_group(rec["group"], repository=repo)
        key = rec.get("split_key", expected)
        if key != expected:
            mismatches += 1
        splits_by_key[key].add(rec["split"])
        owner = _owner_key(key)
        if owner is not None:
            owners_by_split[rec["split"]].add(owner)
        if rec["source"] == "typst-train":
            tt_by_tail[key.split("/")[-1]].add((rec["split"], key))

    cross_overlaps = sum(1 for s in splits_by_key.values() if len(s) > 1)

    unlinked_matches: set[tuple[str, str]] = set()
    for rec in manifest:
        if rec["source"] == "packages" and not rec.get("repository"):
            pkg = rec["group"].split("/", 1)[-1].lower()
            for sp, sk in tt_by_tail.get(pkg, ()):
                if sp != rec["split"]:
                    unlinked_matches.add((rec["group"], sk))

    by_id = {rec["id"]: rec for rec in manifest}
    eval_manifest = [rec for rec in manifest if rec["split"] == "eval"]
    case_files = {c["file_id"] for c in cases}
    case_raw_groups = {by_id[fid]["group"] for fid in case_files if fid in by_id}
    case_split_key_counts = collections.Counter(
        by_id[c["file_id"]].get("split_key", by_id[c["file_id"]]["group"])
        for c in cases
        if c["file_id"] in by_id
    )
    mid_lens = sorted(len(c["middle"]) for c in cases)

    return {
        "kept_files": len(manifest),
        "unique_split_keys": len(splits_by_key),
        "split_key_mismatches": mismatches,
        "cross_split_key_overlaps": cross_overlaps,
        "unlinked_packages_cross_split_name_matches": len(unlinked_matches),
        "eval_split_files": len(eval_manifest),
        "eval_split_raw_groups": len({rec["group"] for rec in eval_manifest}),
        "eval_split_unique_split_keys": len({rec.get("split_key", rec["group"]) for rec in eval_manifest}),
        "eval_cases_count": len(cases),
        "eval_cases_files": len(case_files),
        "eval_cases_raw_groups": len(case_raw_groups),
        "eval_cases_unique_split_keys": len(case_split_key_counts),
        "eval_owners": len(owners_by_split["eval"]),
        "eval_owners_also_in_train": len(owners_by_split["eval"] & owners_by_split["train"]),
        "top_eval_split_keys": [
            {"split_key": sk, "cases": n} for sk, n in case_split_key_counts.most_common(5)
        ],
        "span_lengths": {
            "min_chars": mid_lens[0] if mid_lens else 0,
            "median_chars": mid_lens[len(mid_lens) // 2] if mid_lens else 0,
            "max_chars": mid_lens[-1] if mid_lens else 0,
            "gt_200_chars": sum(x > 200 for x in mid_lens),
            "gt_250_chars": sum(x > 250 for x in mid_lens),
        },
        "ground_truth_compile_rate": round(ground_truth_compile_rate, 4),
        "grouping_method": (
            "Normalized typst.toml repository URL (or homepage git URL) for typst/packages "
            "and GitHub repository URL for Typst-Train via typstfim/split.py canonical_group()."
        ),
    }


def vacuous_breakdown(
    models_rows: dict[str, list[dict[str, Any]]],
    empty_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute aggregate metrics split by whether predicting '' compiles or fails."""
    vac_ids = {r["case_id"] for r in empty_rows if r["compiles"]}
    nonvac_ids = {r["case_id"] for r in empty_rows if not r["compiles"]}
    out: dict[str, Any] = {
        "vacuous_cases": len(vac_ids),
        "non_vacuous_cases": len(nonvac_ids),
        "models": {},
    }
    for name, rows in models_rows.items():
        vac = [r for r in rows if r["case_id"] in vac_ids]
        nonvac = [r for r in rows if r["case_id"] in nonvac_ids]
        out["models"][name] = {
            "vacuous": _aggregate(vac),
            "non_vacuous": _aggregate(nonvac),
        }
    return out


def compare_models(
    cand_rows: list[dict[str, Any]],
    ref_rows: list[dict[str, Any]],
    cid_to_cluster: dict[str, str],
    resamples: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute item-level and cluster-bootstrapped paired comparisons on shared case IDs."""
    cand_map = {r["case_id"]: r for r in cand_rows}
    ref_map = {r["case_id"]: r for r in ref_rows}
    cids = sorted(set(cand_map) & set(ref_map))

    clusters = sorted({cid_to_cluster[cid] for cid in cids})
    cluster_cids = {cl: [cid for cid in cids if cid_to_cluster[cid] == cl] for cl in clusters}

    result: dict[str, Any] = {}
    for idx, metric in enumerate(("compile_rate", "exact_match", "edit_similarity")):
        field = "compiles" if metric == "compile_rate" else metric
        diffs = [float(cand_map[cid][field]) - float(ref_map[cid][field]) for cid in cids]
        cl_diffs = [
            [float(cand_map[cid][field]) - float(ref_map[cid][field]) for cid in cluster_cids[cl]]
            for cl in clusters
        ]
        delta = round(sum(diffs) / len(diffs), 4) if diffs else 0.0
        entry: dict[str, Any] = {
            "delta": delta,
            "ci95": paired_bootstrap_ci(diffs, resamples=resamples, seed=seed + idx * 17),
            "cluster_ci95": cluster_bootstrap_ci(cl_diffs, resamples=resamples, seed=seed + idx * 17 + 1),
        }
        if field in ("compiles", "exact_match"):
            wins = sum(1 for cid in cids if cand_map[cid][field] and not ref_map[cid][field])
            losses = sum(1 for cid in cids if not cand_map[cid][field] and ref_map[cid][field])
            entry["wins"] = wins
            entry["losses"] = losses
            entry["mcnemar_p"] = float(f"{mcnemar_exact_p(wins, losses):.2e}")
        result[metric] = entry
    return result


def _load_single_model_rows(path: pathlib.Path, preferred_key: str = "tuned") -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if "cases" in data and isinstance(data["cases"], list):
            return data["cases"]
        if "per_case" in data and isinstance(data["per_case"], dict):
            pc = data["per_case"]
            if preferred_key in pc:
                return pc[preferred_key]
            if len(pc) == 1:
                return next(iter(pc.values()))
        if preferred_key in data and isinstance(data[preferred_key], list):
            return data[preferred_key]
    raise ValueError(f"Unrecognized per-case result structure in {path}")


def _load_baseline_rows(path: pathlib.Path) -> dict[str, list[dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "per_case" in data and isinstance(data["per_case"], dict):
        data = data["per_case"]
    if not isinstance(data, dict):
        raise ValueError(f"Expected model mapping in {path}")
    return {k: v for k, v in data.items() if isinstance(v, list)}


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    manifest = [json.loads(line) for line in args.manifest.open(encoding="utf-8")]
    cases = [json.loads(line) for line in args.cases.open(encoding="utf-8")]

    gt_compile_rate = 1.0
    if args.verify_ground_truth:
        gt_preds = {c["case_id"]: c["middle"] for c in cases}
        gt_scored = score_predictions(cases, gt_preds, args.base_dir.resolve(), workers=args.workers)
        gt_compile_rate = gt_scored["overall"]["compile_rate"]

    split_audit = audit_manifest_splits(manifest, cases, ground_truth_compile_rate=gt_compile_rate)

    baselines = _load_baseline_rows(args.baselines)
    all_models: dict[str, list[dict[str, Any]]] = dict(baselines)
    candidates: dict[str, list[dict[str, Any]]] = {}

    if args.tuned_fp16 is not None:
        rows = _load_single_model_rows(args.tuned_fp16, preferred_key="tuned")
        all_models["tuned_fp16"] = rows
        candidates["tuned_fp16"] = rows
    elif "tuned" in baselines:
        candidates["tuned_fp16"] = baselines["tuned"]
    if args.tuned_q8 is not None:
        rows = _load_single_model_rows(args.tuned_q8)
        all_models["tuned_Q8_0"] = rows
        candidates["tuned_Q8_0"] = rows
    if args.tuned_q4 is not None:
        rows = _load_single_model_rows(args.tuned_q4)
        all_models["tuned_Q4_K_M"] = rows
        candidates["tuned_Q4_K_M"] = rows

    by_id = {rec["id"]: rec for rec in manifest}
    cid_to_cluster = {
        c["case_id"]: by_id[c["file_id"]].get("split_key", by_id[c["file_id"]]["group"])
        for c in cases
    }

    empty_rows = baselines["empty"]
    empty_by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in empty_rows:
        empty_by_cat[row["category"]].append(row)

    paired: dict[str, dict[str, Any]] = {}
    ref_keys = [k for k in ("base", "base_3b", "base_7b") if k in baselines]
    for cand_name, cand_rows in candidates.items():
        paired[cand_name] = {}
        for ref_name in ref_keys:
            paired[cand_name][f"vs_{ref_name}"] = compare_models(
                cand_rows,
                baselines[ref_name],
                cid_to_cluster,
                resamples=args.resamples,
                seed=args.seed,
            )

    payload = {
        "date": datetime.date.today().isoformat(),
        "num_cases": len(cases),
        "bootstrap_resamples": args.resamples,
        "bootstrap_clusters": split_audit["eval_cases_unique_split_keys"],
        "split_audit": split_audit,
        "empty_baseline": {
            "overall": _aggregate(empty_rows),
            "by_category": {cat: _aggregate(rows) for cat, rows in sorted(empty_by_cat.items())},
        },
        "vacuous_breakdown": vacuous_breakdown(all_models, empty_rows),
        "paired_comparisons": paired,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved evaluation audit to: {args.output}")


if __name__ == "__main__":
    main()
