#!/usr/bin/env python3
"""Evaluate typst-fim and baseline models on held-out Typst fill-in-the-middle cases.

Supports `empty`, `base` (Qwen2.5-Coder-1.5B), `base_3b` (Qwen2.5-Coder-3B),
`base_7b` (Qwen2.5-Coder-7B, auto 4-bit NF4 under 20 GiB VRAM), `prior`
(TechxGenus/Typst-Coder-1.5B), and `tuned` (LoRA adapter on Qwen2.5-Coder-1.5B).

    uv run --extra train python eval/run_eval.py \
      --models empty,base,base_3b,base_7b,prior,tuned \
      --adapter work/train_out/adapters/full \
      --output results/eval_fp16.json
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.metrics import check_gate, score_predictions

SINGLE_LINE_CATS = {"line", "markup"}
STOP_STRINGS = ("<|endoftext|>", "<|file_sep|>", "<|fim_pad|>", "<fim_pad>")
STYLE_STOP_TOKENS = {
    "qwen": ("<|endoftext|>", "<|file_sep|>", "<|fim_pad|>"),
    "yi": ("<fim_pad>",),
}
VALID_MODELS = ("empty", "base", "base_3b", "base_7b", "prior", "tuned")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate typst-fim models with typst compile.")
    p.add_argument("--cases", type=pathlib.Path, default=ROOT / "work/eval_cases.jsonl")
    p.add_argument("--base-dir", type=pathlib.Path, default=ROOT)
    p.add_argument(
        "--models",
        default="empty,base,base_3b,base_7b,prior,tuned",
        help=f"Comma-separated subset of: {','.join(VALID_MODELS)}",
    )
    p.add_argument("--adapter", type=pathlib.Path, default=None, help="LoRA adapter directory for 'tuned'.")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--workers", type=int, default=8, help="Parallel typst compile workers.")
    p.add_argument("--output", type=pathlib.Path, default=ROOT / "results/eval_fp16.json")
    p.add_argument("--save-preds", type=pathlib.Path, default=None, help="Optional path for per-case predictions.")
    return p.parse_args(argv)


def format_prompt(case: dict, style: str) -> str:
    if style == "qwen":
        return f"<|fim_prefix|>{case['prefix']}<|fim_suffix|>{case['suffix']}<|fim_middle|>"
    if style == "yi":
        return f"<fim_prefix>{case['prefix']}<fim_suffix>{case['suffix']}<fim_middle>"
    raise ValueError(f"Unknown prompt style: {style}")


def resolve_eos_token_ids(tok, style: str) -> list[int]:
    """Return deduplicated EOS and FIM stop token IDs supported by `tok`."""
    ids: list[int] = []
    eos = getattr(tok, "eos_token_id", None)
    if isinstance(eos, int):
        ids.append(eos)
    elif isinstance(eos, (list, tuple)):
        ids.extend(i for i in eos if isinstance(i, int))

    unk = getattr(tok, "unk_token_id", None)
    for token_str in STYLE_STOP_TOKENS.get(style, ()):
        tid = tok.convert_tokens_to_ids(token_str)
        if isinstance(tid, int) and tid != unk and tid not in ids:
            if tok.convert_ids_to_tokens(tid) == token_str:
                ids.append(tid)
    return ids


def clean_generation(text: str, category: str) -> str:
    for stop in STOP_STRINGS:
        if stop in text:
            text = text.split(stop, 1)[0]
    if category in SINGLE_LINE_CATS and "\n" in text:
        text = text.split("\n", 1)[0]
    return text


def decode_and_clean(tok, gen_ids: list[int], stop_ids: set[int], category: str) -> str:
    """Truncate generated token IDs at the first stop token ID before decoding."""
    cut = len(gen_ids)
    for idx, tid in enumerate(gen_ids):
        if tid in stop_ids:
            cut = idx
            break
    raw = tok.decode(gen_ids[:cut], skip_special_tokens=True)
    return clean_generation(raw, category)


def main(argv: list[str] | None = None) -> None:
    cli = parse_args(argv)
    requested = [m.strip() for m in cli.models.split(",") if m.strip()]
    unknown = [m for m in requested if m not in VALID_MODELS]
    if unknown:
        raise SystemExit(f"Unknown model keys: {unknown}. Choose from: {VALID_MODELS}")
    if "tuned" in requested and cli.adapter is None:
        raise SystemExit("--adapter is required when 'tuned' is in --models.")

    import peft
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cases = [json.loads(line) for line in cli.cases.open(encoding="utf-8")]
    base_dir = cli.base_dir.resolve()
    typst_ver = subprocess.run(["typst", "--version"], capture_output=True, text=True, check=True).stdout.strip()

    has_cuda = torch.cuda.is_available()
    cap = torch.cuda.get_device_capability() if has_cuda else (0, 0)
    use_bf16 = has_cuda and cap[0] >= 8 and torch.cuda.is_bf16_supported()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if has_cuda else 0.0
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_4bit_7b = has_cuda and vram_gb < 20.0
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "cpu"
    print(f"Loaded {len(cases)} cases | GPU: {gpu_name} ({vram_gb:.1f} GiB) | 7B 4-bit={use_4bit_7b}", flush=True)

    def run_model(
        model_id: str,
        style: str,
        adapter_dir: pathlib.Path | None = None,
        load_in_4bit: bool = False,
    ) -> dict[str, str]:
        t0 = time.monotonic()
        tok = AutoTokenizer.from_pretrained(model_id)
        load_kwargs: dict = {"device_map": "auto"}
        if load_in_4bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        else:
            load_kwargs["dtype"] = dtype
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        if adapter_dir is not None:
            model = PeftModel.from_pretrained(model, str(adapter_dir))
        model.eval()

        eos_ids = resolve_eos_token_ids(tok, style)
        eos_set = set(eos_ids)
        pad_id = tok.eos_token_id if tok.eos_token_id is not None else eos_ids[0]

        preds: dict[str, str] = {}
        for idx, c in enumerate(cases, 1):
            prompt = format_prompt(c, style)
            inp = tok(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inp,
                    max_new_tokens=cli.max_new_tokens,
                    do_sample=False,
                    eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
                    pad_token_id=pad_id,
                )
            gen_ids = out[0][inp["input_ids"].shape[-1] :].tolist()
            preds[c["case_id"]] = decode_and_clean(tok, gen_ids, eos_set, c["category"])
            if idx % 100 == 0:
                print(f"  [{model_id}] {idx}/{len(cases)} ({time.monotonic() - t0:.1f}s)", flush=True)

        del model
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()
        print(f"  [{model_id}] finished in {time.monotonic() - t0:.1f}s", flush=True)
        return preds

    results: dict[str, dict] = {}
    all_preds: dict[str, dict[str, str]] = {}

    def save() -> None:
        gate = check_gate(results) if "tuned" in results and "base" in results else None
        payload = {
            "date": datetime.date.today().isoformat(),
            "num_cases": len(cases),
            "complete": sorted(results) == sorted(requested),
            "models": {
                k: {"overall": v["overall"], "by_category": v["by_category"]}
                for k, v in results.items()
            },
            "gate": gate,
            "versions": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "peft": peft.__version__,
                "typst": typst_ver,
                "gpu": gpu_name,
                "base_7b_quant": "nf4" if use_4bit_7b else ("bf16" if use_bf16 else "fp16"),
            },
        }
        cli.output.parent.mkdir(parents=True, exist_ok=True)
        cli.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if cli.save_preds is not None:
            cli.save_preds.parent.mkdir(parents=True, exist_ok=True)
            cli.save_preds.write_text(
                json.dumps(
                    {
                        "predictions": all_preds,
                        "per_case": {k: v["cases"] for k, v in results.items()},
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    specs = {
        "empty": None,
        "base": ("Qwen/Qwen2.5-Coder-1.5B", "qwen", None, False),
        "base_3b": ("Qwen/Qwen2.5-Coder-3B", "qwen", None, False),
        "base_7b": ("Qwen/Qwen2.5-Coder-7B", "qwen", None, use_4bit_7b),
        "prior": ("TechxGenus/Typst-Coder-1.5B", "yi", None, False),
        "tuned": ("Qwen/Qwen2.5-Coder-1.5B", "qwen", cli.adapter, False),
    }

    for name in requested:
        print(f"Evaluating {name}...", flush=True)
        spec = specs[name]
        if spec is None:
            preds = {c["case_id"]: "" for c in cases}
        else:
            model_id, style, adapter_dir, load_4bit = spec
            preds = run_model(model_id, style, adapter_dir=adapter_dir, load_in_4bit=load_4bit)
        all_preds[name] = preds
        results[name] = score_predictions(cases, preds, base_dir, workers=cli.workers)
        print(f"{name}: {results[name]['overall']}", flush=True)
        save()

    print("Saved evaluation report to:", cli.output, flush=True)


if __name__ == "__main__":
    main()
