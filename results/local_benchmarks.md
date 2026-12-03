# Export and local benchmark results

Date: 2026-12-03. Measurements come from `export/merge_lora.py`, `llama.cpp` `b12894` (CUDA 12.8 on an RTX 3050 6 GB Laptop GPU), and `export/eval_and_bench_gguf.py` over all 427 zero-leakage held-out evaluation cases (`typst` `0.15.1`).

## Export and quantization

`export/merge_lora.py` merged the clean 1-epoch LoRA adapter (1,765 steps, validation loss `0.8618`, `<|fim_prefix|>` preserved on trimmed rows) into `Qwen/Qwen2.5-Coder-1.5B` in fp16 on CPU, then `convert_hf_to_gguf.py` and `llama-quantize` produced three GGUF files:

| File | Quantization | Size |
| --- | --- | ---: |
| `typst-fim-1.5b-f16.gguf` | `F16` | 2,944.7 MiB |
| `typst-fim-1.5b-Q8_0.gguf` | `Q8_0` | 1,570.3 MiB |
| `typst-fim-1.5b-Q4_K_M.gguf` | `Q4_K_M` | 940.4 MiB |

## Held-out quality (427 strictly unseen cases)

All models were scored locally in the same `typst 0.15.1` environment where all 427 ground-truth spans compile (`1.0000`). Full per-category metrics and paired 95% bootstrap confidence intervals are committed in `results/eval_fp16.json`, `results/eval_gguf_Q8_0.json`, `results/eval_gguf_Q4_K_M.json`, and `results/eval_audit.json`.

| Model | Format | `compile_rate` | `non_empty_rate` | `exact_match` | `edit_similarity` | Gate vs 1.5B base |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `empty` (`""`) | baseline | `0.7728` | `0.0000` | `0.0000` | `0.0000` | vacuous floor |
| `prior` (`TechxGenus/Typst-Coder-1.5B`, chat) | fp16 | `0.3021` | `0.7002` | `0.0000` | `0.0964` | off-the-shelf prior |
| `base` (`Qwen/Qwen2.5-Coder-1.5B`) | fp16 | `0.6464` | `0.9977` | `0.1405` | `0.3859` | baseline |
| `base_3b` (`Qwen/Qwen2.5-Coder-3B`) | fp16 | `0.7096` | `0.9813` | `0.1639` | `0.4250` | 2x generalist |
| `base_7b` (`Qwen/Qwen2.5-Coder-7B`) | 4-bit NF4 | `0.6698` | `0.9859` | `0.1850` | `0.4375` | 4.7x generalist |
| `tuned` (1-epoch LoRA) | fp16 | `0.8267` | `1.0000` | `0.2576` | `0.5465` | pass (`+0.1803` / `+0.1171`) |
| `tuned` (`Q8_0` GGUF) | GGUF | `0.8314` | `1.0000` | `0.2553` | `0.5498` | pass (`+0.1850` / `+0.1148`) |
| `tuned` (`Q4_K_M` GGUF) | GGUF | `0.8454` | `1.0000` | `0.2553` | `0.5442` | pass (`+0.1990` / `+0.1148`) |

Paired statistical checks from `eval/audit_eval.py` and `results/eval_audit.json`, using 5,000 repository-cluster bootstrap resamples across the 73 evaluation `split_key` clusters and two-sided exact McNemar tests:

- `Q8_0` vs `Qwen2.5-Coder-1.5B`: `+0.1850` compile, cluster 95% CI `[+0.1263, +0.2456]`, item 95% CI `[+0.1382, +0.2342]`, `p = 1.61e-13`; `+0.1148` exact match, cluster 95% CI `[+0.0780, +0.1580]`, `p = 1.54e-12`.
- `Q8_0` vs `Qwen2.5-Coder-3B` fp16: `+0.1218` compile, cluster 95% CI `[+0.0714, +0.1746]`, item 95% CI `[+0.0749, +0.1686]`, `p = 4.33e-07`; `+0.0913` exact match, cluster 95% CI `[+0.0575, +0.1287]`, `p = 4.59e-07`.
- `Q8_0` vs `Qwen2.5-Coder-7B` 4-bit NF4: `+0.1616` compile, cluster 95% CI `[+0.1054, +0.2156]`, item 95% CI `[+0.1148, +0.2084]`, `p = 3.70e-11`; `+0.0703` exact match, cluster 95% CI `[+0.0381, +0.1071]`, `p = 1.00e-04`.

Non-vacuous subset, covering the 97 evaluation cases where predicting `""` fails to compile:

| Model | Non-vacuous compile | Non-vacuous exact match | Non-vacuous edit similarity |
| --- | ---: | ---: | ---: |
| `Qwen/Qwen2.5-Coder-1.5B` fp16 | `0.5258` | `0.1959` | `0.4263` |
| `Qwen/Qwen2.5-Coder-3B` fp16 | `0.6289` | `0.2165` | `0.5070` |
| `Qwen/Qwen2.5-Coder-7B` 4-bit NF4 | `0.6186` | `0.2784` | `0.5110` |
| `typst-fim` fp16 | `0.7732` | `0.3505` | `0.6276` |
| `typst-fim` `Q8_0` GGUF | `0.7732` | `0.3402` | `0.6206` |
| `typst-fim` `Q4_K_M` GGUF | `0.7938` | `0.3505` | `0.6280` |

## Local latency on RTX 3050 6 GB

`llama-bench` (`-ngl 99 -r 5`, CUDA backend, `llama.cpp` `b12894`):

| Model | `pp512` (tok/s) | `pp1500` (tok/s) | `tg64` (tok/s) | `tg128` (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| `Q4_K_M` | `5194.8 ± 402.9` | `5110.8 ± 30.4` | `106.6 ± 0.1` | `106.5 ± 0.1` |
| `Q8_0` | `5355.7 ± 29.7` | `5182.3 ± 23.2` | `71.3 ± 0.1` | `71.3 ± 0.0` |

End-to-end streaming HTTP `/completion` timings (`llama-server -ngl 99 -c 8192 -np 1 --cache-ram 0`, 15 uncached runs per prompt length, `n_predict=32`):

| Model | Prompt tokens | Median TTFT | p95 TTFT | Median gen (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| `Q8_0` | 512 | `98.4 ms` | `98.8 ms` | `67.1` |
| `Q8_0` | 1,500 | `292.2 ms` | `293.2 ms` | `67.9` |
| `Q4_K_M` | 512 | `99.9 ms` | `100.5 ms` | `97.4` |
| `Q4_K_M` | 1,500 | `299.1 ms` | `300.6 ms` | `98.8` |

## Serving notes

Use `typst-fim-1.5b-Q8_0.gguf` as the default local model on a 6 GB GPU. It uses 1.53 GiB of VRAM, matches fp16 quality (`0.8314` compile rate, `0.2553` exact match, `0.5498` edit similarity), and stays under 300 ms median uncached time to first token at both 512 tokens (`98.4 ms`) and 1,500 tokens (`292.2 ms`). Use `typst-fim-1.5b-Q4_K_M.gguf` (940.4 MiB) when memory is tighter or faster decode (`97.4 tok/s` vs `67.1 tok/s`) matters; it scores `0.8454` compile rate, `0.2553` exact match, and `299.1 ms` median TTFT at 1,500 tokens.

- Use `-c 8192` when serving full Typst files, because dense Unicode/CJK files in the held-out set tokenize up to 4,151 tokens inside the 6,000-character context window.
- Set `--cache-ram 0` (or a small cap such as `--cache-ram 256`) on memory-constrained hosts. The `llama-server` default (`--cache-ram 8192`) retains KV states across prompts and can exhaust host RAM and trigger swap.
