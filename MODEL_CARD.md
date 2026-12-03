---
license: apache-2.0
base_model: Qwen/Qwen2.5-Coder-1.5B
language:
  - en
library_name: transformers
tags:
  - typst
  - code
  - fim
  - fill-in-the-middle
  - qwen2.5-coder
  - lora
  - gguf
datasets:
  - typst/packages
  - TechxGenus/Typst-Train
---

# typst-fim-1.5b

`typst-fim-1.5b` is a Typst-specialist LoRA fine-tune of `Qwen/Qwen2.5-Coder-1.5B` for fill-in-the-middle code completion in [Typst](https://typst.app/). It was trained on 50,906 compile-verified Typst fill-in-the-middle examples and 5,567 plain Typst documents, then evaluated by splicing generated completions back into their source trees and running `typst compile`.

- Hugging Face repository: [huggingface.co/faye1e/typst-fim-1.5b](https://huggingface.co/faye1e/typst-fim-1.5b)
- Source repository: [github.com/monicafaye/typst-fim](https://github.com/monicafaye/typst-fim)
- Base model: `Qwen/Qwen2.5-Coder-1.5B`
- Typst version targeted: `0.15.1`
- License: Apache-2.0

## Artifacts

| Artifact | Format | Size | Recommended use |
| --- | --- | ---: | --- |
| `typst-fim-1.5b-Q8_0.gguf` | GGUF `Q8_0` | 1,570.3 MiB | Default local model on 6 GB or larger GPUs. Matches fp16 quality under 300 ms TTFT. |
| `typst-fim-1.5b-Q4_K_M.gguf` | GGUF `Q4_K_M` | 940.4 MiB | Tighter VRAM or RAM budgets, or when higher token decode speed (`97.4 tok/s`) matters. |
| `model.safetensors` (repo root) | Safetensors `fp16` | ~3.0 GiB | Direct `transformers` or `vLLM` serving, or source weights for custom `llama.cpp` quantizations. |
| `adapters_full/` | PEFT LoRA adapter | ~133 MiB | Loading on top of `Qwen/Qwen2.5-Coder-1.5B` with `peft`. |

## Prompt format

The model uses the Qwen2.5-Coder prefix-suffix-middle tokens:

```text
<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>
```

Stop generation on `<|endoftext|>`, `<|file_sep|>`, and `<|fim_pad|>`. For single-line editor completions, also stop on `\n`.

## Usage

### Local serving with llama.cpp

Download the `Q8_0` GGUF and start `llama-server`:

```sh
huggingface-cli download faye1e/typst-fim-1.5b typst-fim-1.5b-Q8_0.gguf --local-dir .

llama-server \
  -m typst-fim-1.5b-Q8_0.gguf \
  -ngl 99 -c 8192 -np 1 --cache-ram 256 --port 8012
```

Send a fill-in-the-middle request to `/completion`:

```sh
curl -s http://127.0.0.1:8012/completion \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "<|fim_prefix|>#set page(paper: \"a4\", margin: <|fim_suffix|>)\n= Introduction\n<|fim_middle|>",
    "n_predict": 64,
    "temperature": 0.0,
    "stop": ["<|endoftext|>", "<|file_sep|>", "<|fim_pad|>"]
  }'
```

### Python with transformers (merged fp16)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "faye1e/typst-fim-1.5b"

tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="auto").eval()

prompt = '<|fim_prefix|>$ sum_(i=1)^n i = <|fim_suffix|> $\n<|fim_middle|>'
inputs = tok(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=64, do_sample=False, eos_token_id=tok.eos_token_id)
print(tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

### Python with PEFT adapter

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen2.5-Coder-1.5B"

tok = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(base, "faye1e/typst-fim-1.5b", subfolder="adapters_full").eval()
```

## Training data and procedure

We collected `.typ` files from the latest version of every package in `typst/packages` (commit `c46da27452ad970fbf0c94c2e03dc7ddad16692b`) and the Typst subset of `TechxGenus/Typst-Train`, keeping only files with permissive SPDX licenses (MIT, Apache-2.0, MIT-0, Unlicense, BSD, ISC, CC0-1.0, and valid boolean expressions parsed by `typstfim/licenses.py`). Every file had to compile with `typst 0.15.1` using its package version directory as `--root`.

After whitespace-normalized exact deduplication and MinHash near-deduplication (5-token shingles, Jaccard threshold `0.8`), 12,888 files across 1,999 canonical repository keys remained. Each package's `typst.toml` `repository` URL (or git-hosted `homepage`) was normalized to `<host>/<owner>/<repo>` alongside `Typst-Train` repository URLs before hashing into 90% train, 5% validation, and 5% evaluation splits, yielding zero cross-split repository overlaps.

Training hyperparameters:

- Method: `fp16` LoRA (fp32 adapter weights) on all seven attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- Rank and alpha: `r = 32`, `alpha = 64`, dropout `0.05` (36,929,536 trainable parameters, 2.34% of total weights).
- Loss masking and trimming: prompt tokens masked to `-100` on fill-in-the-middle rows so gradients apply only to completion tokens; sequences exceeding 2,048 tokens (3,994 training rows and 126 validation rows) were left-trimmed while preserving the leading `<|fim_prefix|>` token.
- Schedule: 1 epoch (1,765 steps), cosine decay, peak learning rate `2e-4`, 3% warmup, effective batch size 32, max sequence length 2,048.
- Validation loss: `0.9497` at step 200 down monotonically to `0.8618` at step 1,765 across 2,367 validation examples, dropping by `0.0003` over the final 165 steps. Full training and validation curves are saved in `results/train_summary.json`.

## Evaluation

All models were evaluated on the same 427 strictly unseen held-out fill-in-the-middle cases across 73 canonical repository groups and 244 files, using greedy decoding and a 64-token cap, then scored locally in the same `typst 0.15.1` environment where all 427 ground-truth spans compile at `1.0000`. Single-line categories (`line`, `markup`) truncate at the first newline.

### Overall metrics (427 strictly unseen cases)

| Model | Format | Compile rate | Non-empty rate | Exact match | Edit similarity |
| --- | --- | ---: | ---: | ---: | ---: |
| Empty string `""` | baseline | `0.7728` | `0.0000` | `0.0000` | `0.0000` |
| `TechxGenus/Typst-Coder-1.5B` (chat-tuned) | fp16 | `0.3021` | `0.7002` | `0.0000` | `0.0964` |
| `Qwen/Qwen2.5-Coder-1.5B` | fp16 | `0.6464` | `0.9977` | `0.1405` | `0.3859` |
| `Qwen/Qwen2.5-Coder-3B` | fp16 | `0.7096` | `0.9813` | `0.1639` | `0.4250` |
| `Qwen/Qwen2.5-Coder-7B` | 4-bit NF4 | `0.6698` | `0.9859` | `0.1850` | `0.4375` |
| `typst-fim` LoRA | fp16 | `0.8267` | `1.0000` | `0.2576` | `0.5465` |
| `typst-fim` `Q8_0` GGUF | GGUF | `0.8314` | `1.0000` | `0.2553` | `0.5498` |
| `typst-fim` `Q4_K_M` GGUF | GGUF | `0.8454` | `1.0000` | `0.2553` | `0.5442` |

Because empty spans in `code_block`, `math`, `set_show`, and `markup` often still compile in Typst, the empty-string baseline compiles on 330 of 427 cases, or `77.28%`, at `0.0000` exact match. On the 97 non-vacuous cases where `""` fails to compile, `typst-fim` reaches `0.7732` compile rate and `0.3505` exact match in fp16, and `0.7732` compile rate and `0.3402` exact match in `Q8_0`, compared to `0.5258` and `0.1959` for `Qwen/Qwen2.5-Coder-1.5B`, `0.6289` and `0.2165` for `3B` fp16, and `0.6186` and `0.2784` for `7B` 4-bit NF4. All three `typst-fim` variants produce non-empty completions on all 427 cases.

Using 5,000 repository-cluster bootstrap resamples across the 73 evaluation repository keys in `eval/audit_eval.py`, `typst-fim` `Q8_0` beats `Qwen/Qwen2.5-Coder-7B` 4-bit NF4 by `+0.1616` compile rate with cluster 95% CI `[+0.1054, +0.2156]` and two-sided McNemar `p = 3.70e-11`, and by `+0.0703` exact match with cluster 95% CI `[+0.0381, +0.1071]` and `p = 1.00e-04`. Because `7B` ran in 4-bit NF4 on a 16 GB GPU, `Qwen/Qwen2.5-Coder-3B` fp16 is the largest full-precision baseline, where `typst-fim` `Q8_0` gains `+0.1218` compile rate with cluster 95% CI `[+0.0714, +0.1746]` and `+0.0913` exact match with cluster 95% CI `[+0.0575, +0.1287]`.

`TechxGenus/Typst-Coder-1.5B` uses `<|im_end|>` as its end-of-sequence token and its model card documents chat prompting rather than fill-in-the-middle training. Its row is included as an off-the-shelf Typst check rather than a direct fill-in-the-middle competitor.

### Per-category compile rate and exact match (427 cases)

| Category | Cases | Empty compile | 1.5B base compile | 7B NF4 compile | Tuned fp16 compile | Q8_0 compile | 1.5B base EM | 7B NF4 EM | Tuned fp16 EM | Q8_0 EM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `markup` | 53 | `1.0000` | `0.8679` | `0.8302` | `0.8491` | `0.8491` | `0.1132` | `0.1321` | `0.1887` | `0.2264` |
| `line` | 70 | `0.4000` | `0.8000` | `0.8429` | `0.9000` | `0.9000` | `0.3000` | `0.3857` | `0.4000` | `0.3857` |
| `code_block` | 70 | `0.9714` | `0.6571` | `0.5857` | `0.8429` | `0.8571` | `0.1714` | `0.1857` | `0.2714` | `0.2714` |
| `math` | 24 | `0.9583` | `0.5000` | `0.6250` | `0.8750` | `0.8750` | `0.0833` | `0.2083` | `0.3333` | `0.3333` |
| `multiline` | 70 | `0.6000` | `0.5143` | `0.6000` | `0.7571` | `0.7714` | `0.0571` | `0.0857` | `0.1143` | `0.0857` |
| `call_args` | 70 | `0.6857` | `0.6143` | `0.6857` | `0.8286` | `0.8286` | `0.2000` | `0.2714` | `0.4143` | `0.4143` |
| `set_show` | 70 | `0.9714` | `0.5286` | `0.5286` | `0.7714` | `0.7714` | `0.0143` | `0.0286` | `0.1143` | `0.1143` |

### Local latency on RTX 3050 6 GB

Measured with `llama-server` (`llama.cpp` `b12894`, CUDA 12.8, `-ngl 99 -c 8192 -np 1 --cache-ram 0`) over 15 uncached streaming runs per prompt size (`n_predict = 32`):

| Model | Prompt tokens | Median TTFT | p95 TTFT | Median generation (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| `Q8_0` | 512 | `98.4 ms` | `98.8 ms` | `67.1` |
| `Q8_0` | 1,500 | `292.2 ms` | `293.2 ms` | `67.9` |
| `Q4_K_M` | 512 | `99.9 ms` | `100.5 ms` | `97.4` |
| `Q4_K_M` | 1,500 | `299.1 ms` | `300.6 ms` | `98.8` |

## Limitations and serving notes

- **Typst-only specialist.** Training used 100% Typst code. Retention on general programming languages (Python, Rust, JavaScript) was not evaluated, so deploy this model specifically for `.typ` files rather than as a general-purpose code completer.
- **Typst version.** Training and compile verification used Typst `0.15.1`. APIs added or changed in later Typst releases do not appear in the training set.
- **Unseen package APIs in `set_show`.** `set_show` rules remain the lowest-scoring category at `77.14%` compile rate and `11.43%` exact match. Common failures include guessing package-named `#show` entry points after wildcard imports and inventing template keyword arguments or image paths that are not defined in the imported package.
- **Owner-level split scope and 64-token evaluation cap.** Splitting by canonical repository URL eliminates cross-split repository overlap across all 1,999 keys, while separate repositories owned by the same account remain independent; 21 of 68 repository owners in `eval` also own different repositories in `train`. In addition, evaluation caps generation at 64 tokens while 37 of 427 reference spans exceed 200 characters, mostly in `code_block` and `set_show`.
- **Context and RAM cache bounds.** Training used a 2,048-token cap, while dense Unicode and CJK files in the held-out set tokenize up to 4,151 tokens within 6,000 characters. Serve with `-c 8192`. `llama-server` defaults to `--cache-ram 8192`, which can fill host RAM and trigger swap thrashing on memory-constrained hosts, so pass `--cache-ram 256` or `--cache-ram 0`.
