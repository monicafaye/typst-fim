"""Evaluate a local GGUF model on the held-out Typst FIM cases and benchmark latency.

Runs against a local llama.cpp `llama-server` (either already running via `--url`
or launched and torn down automatically via `--server-bin` + `--model`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.metrics import check_gate, score_predictions

SINGLE_LINE_CATS = {"line", "markup"}
STOP_STRINGS = ["<|endoftext|>", "<|file_sep|>", "<|fim_pad|>", "<fim_pad>"]


def format_prompt(case: dict) -> str:
    return f"<|fim_prefix|>{case['prefix']}<|fim_suffix|>{case['suffix']}<|fim_middle|>"


def clean_generation(text: str, category: str) -> str:
    for stop in STOP_STRINGS:
        if stop in text:
            text = text.split(stop, 1)[0]
    if category in SINGLE_LINE_CATS and "\n" in text:
        text = text.split("\n", 1)[0]
    return text


def http_json(url: str, payload: dict, timeout: float = 120.0) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_for_health(base_url: str, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return
        except (urllib.error.URLError, TimeoutError, ValueError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"llama-server at {base_url} did not become healthy within {timeout}s")


def tokenize_len(base_url: str, text: str) -> int:
    res = http_json(f"{base_url}/tokenize", {"content": text, "add_special": False, "parse_special": True})
    return len(res["tokens"])


def make_prompt_of_tokens(base_url: str, cases: list[dict], target_tokens: int) -> tuple[str, int]:
    """Build a realistic Typst FIM prompt close to target_tokens using held-out cases."""
    chunks = [c["prefix"] + "\n" + c["suffix"] for c in cases]
    body = ""
    idx = 0
    while tokenize_len(base_url, f"<|fim_prefix|>{body}<|fim_suffix|>\n<|fim_middle|>") < target_tokens:
        body += "\n" + chunks[idx % len(chunks)]
        idx += 1
    # Binary search character slice to hit target_tokens within +/- 2 tokens.
    lo, hi = 0, len(body)
    best = body
    best_n = tokenize_len(base_url, f"<|fim_prefix|>{body}<|fim_suffix|>\n<|fim_middle|>")
    for _ in range(18):
        mid = (lo + hi) // 2
        prompt = f"<|fim_prefix|>{body[:mid]}<|fim_suffix|>\n<|fim_middle|>"
        n = tokenize_len(base_url, prompt)
        if abs(n - target_tokens) < abs(best_n - target_tokens):
            best, best_n = prompt, n
        if n < target_tokens:
            lo = mid + 1
        elif n > target_tokens:
            hi = mid - 1
        else:
            return prompt, n
    return best, best_n


def measure_streaming_request(base_url: str, prompt: str, n_predict: int = 32) -> dict:
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "stop": STOP_STRINGS,
        "cache_prompt": False,
        "stream": True,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/completion",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_token_ms = None
    last_data = {}
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            chunk = json.loads(line[5:].strip())
            if first_token_ms is None and chunk.get("content") is not None:
                first_token_ms = (time.perf_counter() - t0) * 1000.0
            last_data = chunk
    total_ms = (time.perf_counter() - t0) * 1000.0
    timings = last_data.get("timings", {})
    return {
        "ttft_ms": round(first_token_ms if first_token_ms is not None else total_ms, 2),
        "total_ms": round(total_ms, 2),
        "prompt_n": timings.get("prompt_n"),
        "prompt_ms": round(timings.get("prompt_ms", 0.0), 2),
        "prompt_per_second": round(timings.get("prompt_per_second", 0.0), 2),
        "predicted_n": timings.get("predicted_n"),
        "predicted_per_second": round(timings.get("predicted_per_second", 0.0), 2),
    }


def summarize_latency(samples: list[dict]) -> dict:
    ttfts = sorted(s["ttft_ms"] for s in samples)
    pms = sorted(s["prompt_ms"] for s in samples)
    tpss = sorted(s["predicted_per_second"] for s in samples if s["predicted_per_second"])
    p95_idx = min(len(ttfts) - 1, int(round(0.95 * (len(ttfts) - 1))))
    return {
        "runs": len(samples),
        "prompt_tokens": samples[0]["prompt_n"],
        "ttft_ms_median": round(statistics.median(ttfts), 2),
        "ttft_ms_p95": round(ttfts[p95_idx], 2),
        "ttft_ms_mean": round(statistics.mean(ttfts), 2),
        "prompt_ms_median": round(statistics.median(pms), 2),
        "gen_tok_s_median": round(statistics.median(tpss), 2) if tpss else 0.0,
    }


def run_eval(base_url: str, cases: list[dict], workers: int) -> dict:
    preds: dict[str, str] = {}
    t0 = time.perf_counter()
    for idx, c in enumerate(cases, 1):
        res = http_json(
            f"{base_url}/completion",
            {
                "prompt": format_prompt(c),
                "n_predict": 64,
                "temperature": 0.0,
                "stop": STOP_STRINGS,
                "cache_prompt": False,
            },
        )
        preds[c["case_id"]] = clean_generation(res.get("content", ""), c["category"])
        if idx % 100 == 0:
            print(f"  generated {idx}/{len(cases)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    gen_s = round(time.perf_counter() - t0, 1)
    scored = score_predictions(cases, preds, ROOT, workers=workers)
    return {
        "overall": scored["overall"],
        "by_category": scored["by_category"],
        "generation_seconds": gen_s,
    }, preds, scored["cases"]


def run_latency(base_url: str, cases: list[dict], runs: int) -> dict:
    out = {}
    for target in (512, 1500):
        prompt, n_tok = make_prompt_of_tokens(base_url, cases, target)
        # Warmup
        measure_streaming_request(base_url, prompt, n_predict=32)
        samples = [measure_streaming_request(base_url, prompt, n_predict=32) for _ in range(runs)]
        out[f"prompt_{target}"] = summarize_latency(samples)
        print(f"  latency {target} tok (actual {n_tok}): {out[f'prompt_{target}']}", flush=True)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate and benchmark a GGUF model via llama-server.")
    p.add_argument("--model", required=True, help="Path to GGUF model file.")
    p.add_argument("--name", required=True, help="Label for this model (e.g. Q4_K_M, Q8_0).")
    p.add_argument("--server-bin", default="llama-server", help="Path or binary name for llama-server.")
    p.add_argument("--port", type=int, default=8012)
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--ngl", type=int, default=99)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--latency-runs", type=int, default=15)
    p.add_argument("--baseline-json", default=str(ROOT / "results/eval_fp16.json"))
    p.add_argument("--save-preds", default=None, help="Optional path to save per-case predictions and scores.")
    p.add_argument("--output", required=True, help="Path to write JSON report.")
    return p.parse_args(argv)


def resolve_server_bin(raw: str) -> pathlib.Path:
    candidate = pathlib.Path(raw)
    if candidate.exists():
        return candidate.resolve()
    found = shutil.which(raw)
    if found:
        return pathlib.Path(found).resolve()
    raise SystemExit(f"llama-server binary not found: {raw}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    model_path = pathlib.Path(args.model).resolve()
    server_bin = resolve_server_bin(args.server_bin)
    base_url = f"http://127.0.0.1:{args.port}"

    cases = [json.loads(line) for line in open(ROOT / "work/eval_cases.jsonl")]
    print(f"Loaded {len(cases)} eval cases; starting {server_bin.name} for {model_path.name}...", flush=True)

    env = dict(**subprocess.os.environ)
    lib_dir = str(server_bin.parent)
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

    log_path = ROOT / f"work/export/server_{args.name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            [
                str(server_bin),
                "-m", str(model_path),
                "-ngl", str(args.ngl),
                "-c", str(args.ctx),
                "-np", "1",
                "--cache-ram", "0",
                "--port", str(args.port),
                "--host", "127.0.0.1",
            ],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env=env,
        )
        try:
            wait_for_health(base_url, timeout=60.0)
            print(f"Server healthy at {base_url}; running {len(cases)}-case eval...", flush=True)
            eval_res, preds, per_case = run_eval(base_url, cases, workers=args.workers)
            print(f"{args.name} overall: {eval_res['overall']}", flush=True)

            print("Running HTTP latency benchmark...", flush=True)
            lat_res = run_latency(base_url, cases, runs=args.latency_runs)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    gate = None
    baseline_path = pathlib.Path(args.baseline_json)
    if baseline_path.exists():
        base_data = json.loads(baseline_path.read_text())
        merged = {
            "base": base_data["models"]["base"],
            "prior": base_data["models"]["prior"],
            "tuned": eval_res,
        }
        gate = check_gate(merged)
        print("Gate vs fp16 baseline:", json.dumps(gate), flush=True)

    payload = {
        "model": args.name,
        "gguf_file": model_path.name,
        "size_mb": round(model_path.stat().st_size / (1024 * 1024), 1),
        "num_cases": len(cases),
        "eval": eval_res,
        "gate": gate,
        "http_latency": lat_res,
    }
    out_path = pathlib.Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print("Saved:", out_path)
    if args.save_preds:
        preds_path = pathlib.Path(args.save_preds).resolve()
        preds_path.parent.mkdir(parents=True, exist_ok=True)
        preds_path.write_text(json.dumps({"predictions": preds, "cases": per_case}, indent=2) + "\n")
        print("Saved predictions:", preds_path)


if __name__ == "__main__":
    main()
