"""Merge a trained typst-fim LoRA adapter into fp16 base weights for GGUF export."""

from __future__ import annotations

import argparse
import pathlib
import tarfile
import tempfile


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge a typst-fim LoRA adapter into base weights.")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B")
    p.add_argument(
        "--adapter",
        required=True,
        help="Path to an adapter directory or an adapters_<mode>.tar.gz archive.",
    )
    p.add_argument("--output", required=True, help="Output directory for merged safetensors.")
    p.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    return p.parse_args(argv)


def resolve_adapter_dir(adapter_path: pathlib.Path, tmp_dir: pathlib.Path) -> pathlib.Path:
    if adapter_path.is_dir():
        return adapter_path
    if adapter_path.is_file() and adapter_path.name.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(adapter_path) as tf:
            tf.extractall(tmp_dir, filter="data")
        matches = sorted(tmp_dir.glob("**/adapter_config.json"))
        if not matches:
            raise SystemExit(f"No adapter_config.json found inside {adapter_path}")
        return matches[0].parent
    raise SystemExit(f"Adapter path not found: {adapter_path}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    adapter_path = pathlib.Path(args.adapter).resolve()
    out_dir = pathlib.Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        adapter_dir = resolve_adapter_dir(adapter_path, pathlib.Path(tmp))
        print(f"Loading base model {args.base_model} ({args.dtype}) on CPU...")
        tok = AutoTokenizer.from_pretrained(args.base_model)
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            dtype=dtype,
            low_cpu_mem_usage=True,
            device_map="cpu",
        )
        print(f"Merging LoRA adapter from {adapter_dir}...")
        model = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
        print(f"Saving merged model to {out_dir}...")
        model.save_pretrained(out_dir, safe_serialization=True)
        tok.save_pretrained(out_dir)
        print("Merge complete:", out_dir)


if __name__ == "__main__":
    main()
