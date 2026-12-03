#!/usr/bin/env python3
"""Train a LoRA or QLoRA adapter for typst-fim on any CUDA GPU.

Reads hyperparameters from `train/config.yaml`, preserves `<|fim_prefix|>` when
left-trimming sequences above `max_seq_length`, masks prompt tokens to `-100`,
and computes `lm_head` cross-entropy in 1,024-token checkpointed chunks over
unmasked completion tokens only.

    uv run --extra train python train/train.py --mode full --output-dir work/out
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import random
from dataclasses import dataclass
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a typst-fim LoRA / QLoRA adapter.")
    p.add_argument("--config", type=pathlib.Path, default=pathlib.Path("train/config.yaml"))
    p.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("work"))
    p.add_argument("--output-dir", type=pathlib.Path, default=pathlib.Path("work/train_out"))
    p.add_argument("--mode", choices=["smoke", "full"], default="full")
    p.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp16", "4bit"],
        default=None,
        help="Override `precision` from config.yaml.",
    )
    p.add_argument("--chunk-size", type=int, default=1024, help="Active-token lm_head chunk size.")
    p.add_argument("--resume", default="auto", help="'auto', 'none', or a checkpoint directory path.")
    p.add_argument("--skip-sanity", action="store_true", help="Skip post-training 3-prompt sanity check.")
    return p.parse_args(argv)


def load_split(
    fim_path: pathlib.Path,
    plain_path: pathlib.Path,
    max_examples: int = 0,
    seed: int = 0,
) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    with fim_path.open(encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            rows.append(("fim", ex["prompt"], ex["completion"]))
    with plain_path.open(encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            rows.append(("plain", "", ex["text"] + "<|endoftext|>"))
    random.Random(seed).shuffle(rows)
    if max_examples > 0:
        rows = rows[:max_examples]
    return rows


def tokenize_rows(
    rows: list[tuple[str, str, str]],
    tok: Any,
    max_len: int,
    fim_prefix_id: int,
) -> tuple[list[dict[str, list[int]]], int]:
    """Tokenize FIM and plain rows while preserving `<|fim_prefix|>` on left-trimmed prompts."""
    out: list[dict[str, list[int]]] = []
    trimmed = 0
    for kind, prompt, target in rows:
        if kind == "fim":
            p_ids = tok.encode(prompt, add_special_tokens=False)
            t_ids = tok.encode(target, add_special_tokens=False)
            if p_ids and p_ids[0] != fim_prefix_id:
                raise ValueError("FIM prompt must start with <|fim_prefix|>")
            if len(p_ids) + len(t_ids) > max_len:
                trimmed += 1
                keep_p = max(0, max_len - len(t_ids))
                if keep_p > 1 and p_ids:
                    p_ids = p_ids[:1] + p_ids[-(keep_p - 1) :]
                elif keep_p == 1:
                    p_ids = p_ids[:1]
                else:
                    p_ids = []
                t_ids = t_ids[:max_len]
            ids = p_ids + t_ids
            labels = ([-100] * len(p_ids)) + t_ids
        else:
            ids = tok.encode(target, add_special_tokens=False)[:max_len]
            labels = list(ids)
        out.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})
    return out, trimmed


def resolve_precision(cli_precision: str | None, cfg: dict[str, Any], native_bf16: bool) -> tuple[bool, bool]:
    """Resolve (use_4bit, use_bf16) from CLI flag, config.yaml, and GPU capabilities."""
    mode = cli_precision if cli_precision is not None else str(cfg.get("precision", "auto"))
    if mode not in {"auto", "bf16", "fp16", "4bit"}:
        raise ValueError(f"Unsupported precision mode: {mode}")
    if cli_precision is None and cfg.get("load_in_4bit") is True and mode == "auto":
        mode = "4bit"
    if mode == "4bit":
        return True, native_bf16
    if mode == "bf16":
        return False, True
    if mode == "fp16":
        return False, False
    return False, native_bf16


def resolve_batch_config(opt: dict[str, Any], vram_gb: float) -> tuple[int, int, bool]:
    """Resolve (per_device_batch, grad_accum, use_grad_ckpt) from config and GPU VRAM."""
    raw_pdb = opt.get("per_device_batch", "auto")
    if "effective_batch" in opt:
        eff_batch = int(opt["effective_batch"])
    else:
        if raw_pdb == "auto":
            raise ValueError("config optim must set effective_batch when per_device_batch is 'auto'")
        eff_batch = int(raw_pdb) * int(opt.get("grad_accum", 1))

    if raw_pdb == "auto":
        per_device_batch = 8 if vram_gb >= 35 else (4 if vram_gb >= 20 else 2)
        grad_accum = max(1, eff_batch // per_device_batch)
    else:
        per_device_batch = int(raw_pdb)
        if "grad_accum" in opt and "effective_batch" not in opt:
            grad_accum = int(opt["grad_accum"])
        else:
            grad_accum = max(1, eff_batch // per_device_batch)
    use_grad_ckpt = vram_gb < 35
    return per_device_batch, grad_accum, use_grad_ckpt


def main(argv: list[str] | None = None) -> None:
    cli = parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import accelerate
    import peft
    import torch
    import torch.nn.functional as F
    import transformers
    import yaml
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for training.")

    cfg = yaml.safe_load(cli.config.read_text(encoding="utf-8"))
    cap = torch.cuda.get_device_capability()
    native_bf16 = cap[0] >= 8 and torch.cuda.is_bf16_supported()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)

    use_4bit, use_bf16 = resolve_precision(cli.precision, cfg, native_bf16)

    print(
        f"GPU: {gpu_name} | cap: {cap} | VRAM: {vram_gb:.1f} GiB | "
        f"precision: {'4bit' if use_4bit else ('bf16' if use_bf16 else 'fp16')}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    fim_prefix_id = tok.convert_tokens_to_ids("<|fim_prefix|>")
    max_len = int(cfg["max_seq_length"])

    smoke_cfg = cfg["smoke"]
    max_tr = int(smoke_cfg["max_train_examples"]) if cli.mode == "smoke" else 0
    max_va = int(smoke_cfg["max_val_examples"]) if cli.mode == "smoke" else 0

    train_rows = load_split(
        cli.data_dir / "fim_train.jsonl",
        cli.data_dir / "plain_train.jsonl",
        max_examples=max_tr,
        seed=int(cfg["seed"]),
    )
    val_rows = load_split(
        cli.data_dir / "fim_val.jsonl",
        cli.data_dir / "plain_val.jsonl",
        max_examples=max_va,
        seed=int(cfg["seed"]),
    )
    train_ds, train_trimmed = tokenize_rows(train_rows, tok, max_len, fim_prefix_id)
    val_ds, val_trimmed = tokenize_rows(val_rows, tok, max_len, fim_prefix_id)
    print(
        f"Train examples: {len(train_ds)} (trimmed={train_trimmed}), "
        f"Val examples: {len(val_ds)} (trimmed={val_trimmed})",
        flush=True,
    )

    @dataclass
    class PadCollator:
        pad_id: int

        def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
            batch_max = max(len(f["input_ids"]) for f in features)
            batch_ids, batch_mask, batch_labels = [], [], []
            for f in features:
                pad = batch_max - len(f["input_ids"])
                batch_ids.append(f["input_ids"] + [self.pad_id] * pad)
                batch_mask.append(f["attention_mask"] + [0] * pad)
                batch_labels.append(f["labels"] + [-100] * pad)
            return {
                "input_ids": torch.tensor(batch_ids, dtype=torch.long),
                "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
                "labels": torch.tensor(batch_labels, dtype=torch.long),
            }

    dtype = torch.bfloat16 if use_bf16 else torch.float16
    load_kwargs: dict[str, Any] = {"device_map": "auto"}
    if use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    else:
        load_kwargs["dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], **load_kwargs)
    if use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model.enable_input_require_grads()
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=int(cfg["lora"]["r"]),
        lora_alpha=int(cfg["lora"]["alpha"]),
        lora_dropout=float(cfg["lora"]["dropout"]),
        target_modules=cfg["lora"]["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    if not use_bf16 and not use_4bit:
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    trainable_params, all_params = model.get_nb_trainable_parameters()
    model.print_trainable_parameters()

    out_dir = cli.output_dir.resolve()
    run_dir = out_dir / "checkpoints" / cli.mode
    final_dir = out_dir / "adapters" / cli.mode
    run_dir.mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)

    opt = cfg["optim"]
    per_device_batch, grad_accum, use_grad_ckpt = resolve_batch_config(opt, vram_gb)
    max_steps = min(int(smoke_cfg["max_steps"]), 60) if cli.mode == "smoke" else -1
    ckpt_every = min(int(smoke_cfg["checkpoint_every"]), max_steps) if cli.mode == "smoke" else int(cfg["checkpoint_every"])
    eval_every = min(int(smoke_cfg["eval_every"]), max_steps) if cli.mode == "smoke" else int(cfg["eval_every"])
    print(
        f"Batch: per_device={per_device_batch}, grad_accum={grad_accum}, "
        f"effective={per_device_batch * grad_accum}, grad_ckpt={use_grad_ckpt}",
        flush=True,
    )

    args = TrainingArguments(
        output_dir=str(run_dir),
        per_device_train_batch_size=per_device_batch,
        per_device_eval_batch_size=per_device_batch,
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(opt["lr"]),
        lr_scheduler_type=str(opt["schedule"]),
        warmup_steps=float(opt["warmup_ratio"]),
        weight_decay=float(opt["weight_decay"]),
        num_train_epochs=float(opt["epochs"]),
        max_steps=max_steps,
        bf16=use_bf16,
        fp16=not use_bf16,
        train_sampling_strategy="group_by_length",
        logging_steps=10 if cli.mode == "smoke" else 20,
        eval_strategy="steps",
        eval_steps=eval_every,
        prediction_loss_only=True,
        save_strategy="steps",
        save_steps=ckpt_every,
        save_total_limit=3,
        gradient_checkpointing=use_grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_grad_ckpt else None,
        report_to="none",
        seed=int(cfg["seed"]),
    )

    chunk_size = cli.chunk_size

    class ActiveTokenTrainer(Trainer):
        """Compute lm_head logits only on unmasked target tokens in checkpointed chunks."""

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            inner = model.base_model.model.model
            lm_head = model.base_model.model.lm_head
            out = inner(**inputs, use_cache=False)
            hidden = out.last_hidden_state[:, :-1, :]
            shift_labels = labels[:, 1:]
            active = shift_labels != -100
            if not active.any():
                loss = hidden.sum() * 0.0
            else:
                act_h = hidden[active]
                act_t = shift_labels[active]
                total_loss = act_h.new_zeros((), dtype=torch.float32)

                def _chunk_ce(h_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
                    return F.cross_entropy(lm_head(h_c).float(), t_c, reduction="sum")

                for start in range(0, act_t.numel(), chunk_size):
                    h_chunk = act_h[start : start + chunk_size]
                    t_chunk = act_t[start : start + chunk_size]
                    if torch.is_grad_enabled() and h_chunk.requires_grad:
                        chunk_loss = torch.utils.checkpoint.checkpoint(
                            _chunk_ce, h_chunk, t_chunk, use_reentrant=False
                        )
                    else:
                        chunk_loss = _chunk_ce(h_chunk, t_chunk)
                    total_loss = total_loss + chunk_loss
                denom = num_items_in_batch if num_items_in_batch is not None else act_t.numel()
                loss = total_loss / denom
            return (loss, out) if return_outputs else loss

    trainer = ActiveTokenTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=PadCollator(tok.pad_token_id),
    )

    if cli.resume == "none":
        resume_from = None
    elif cli.resume == "auto":
        ckpts = sorted(run_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        resume_from = str(ckpts[-1]) if ckpts else None
    else:
        resume_from = cli.resume

    print("Resuming from:", resume_from, flush=True)
    trainer.train(resume_from_checkpoint=resume_from)
    final_eval = trainer.evaluate()
    print("Final eval:", final_eval, flush=True)

    model.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)
    print("Saved final adapter to:", final_dir, flush=True)

    log_history = trainer.state.log_history
    train_curve = [[int(e["step"]), round(float(e["loss"]), 4)] for e in log_history if "loss" in e and "step" in e]
    eval_curve = []
    seen_eval_steps: set[int] = set()
    for e in log_history:
        if "eval_loss" in e and "step" in e:
            step = int(e["step"])
            if step not in seen_eval_steps:
                seen_eval_steps.add(step)
                eval_curve.append([step, round(float(e["eval_loss"]), 4)])
    global_step = int(trainer.state.global_step)

    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()

    gens: list[str] = []
    if not cli.skip_sanity:
        base = AutoModelForCausalLM.from_pretrained(cfg["base_model"], **load_kwargs)
        reloaded = PeftModel.from_pretrained(base, str(final_dir)).eval()
        prompts = [
            ('<|fim_prefix|>#set page(paper: "a4", margin: ', '<|fim_suffix|>)\n= Title\n<|fim_middle|>'),
            ('<|fim_prefix|>$ sum_(i=1)^n i = ', '<|fim_suffix|> $\n<|fim_middle|>'),
            ('<|fim_prefix|>#show heading: it => {\n  ', '<|fim_suffix|>\n}\n<|fim_middle|>'),
        ]
        for i, (pre, suf) in enumerate(prompts, 1):
            inp = tok(pre + suf, return_tensors="pt").to(reloaded.device)
            with torch.no_grad():
                out = reloaded.generate(**inp, max_new_tokens=48, do_sample=False, eos_token_id=tok.eos_token_id)
            gen = tok.decode(out[0][inp["input_ids"].shape[-1] :], skip_special_tokens=True)
            gens.append(gen)
            print(f"--- Prompt {i} ---\n{gen}", flush=True)

    summary = {
        "mode": cli.mode,
        "base_model": cfg["base_model"],
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "use_bf16": use_bf16,
        "use_4bit": use_4bit,
        "per_device_batch": per_device_batch,
        "grad_accum": grad_accum,
        "trainable_params": trainable_params,
        "all_params": all_params,
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "train_trimmed_rows": train_trimmed,
        "val_trimmed_rows": val_trimmed,
        "global_step": global_step,
        "train_loss_curve": train_curve,
        "eval_loss_curve": eval_curve,
        "final_eval_loss": round(float(final_eval["eval_loss"]), 4),
        "sanity_generations": gens,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "accelerate": accelerate.__version__,
        },
    }
    summary_path = out_dir / f"train_summary_{cli.mode}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Saved training summary to:", summary_path, flush=True)


if __name__ == "__main__":
    main()
