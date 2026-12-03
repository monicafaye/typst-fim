# typst-fim

`typst-fim` is a 1.5B fill-in-the-middle completion model for [Typst](https://typst.app/), together with the compile-verified dataset pipeline, training configuration, and evaluation suite used to build it.

- Weights and GGUF downloads: [huggingface.co/faye1e/typst-fim-1.5b](https://huggingface.co/faye1e/typst-fim-1.5b)
- Model card: [MODEL_CARD.md](MODEL_CARD.md)

## Results

All models ran on the same 427 strictly unseen held-out fill-in-the-middle cases across 73 canonical repository groups and 244 files, drawn from the 76-group evaluation split with zero cross-source repository overlap. Every prediction was spliced back into its source tree and compiled locally with Typst `0.15.1`, where all 427 ground-truth spans compile at `1.0000`.

| Model | Format | Size | Compile rate | Non-empty rate | Exact match | Edit similarity | Median TTFT (512 tok) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty string `""` | baseline | n/a | `0.7728` | `0.0000` | `0.0000` | `0.0000` | n/a |
| `TechxGenus/Typst-Coder-1.5B` (chat-tuned) | fp16 | 3.0 GiB | `0.3021` | `0.7002` | `0.0000` | `0.0964` | n/a |
| `Qwen/Qwen2.5-Coder-1.5B` | fp16 | 3.0 GiB | `0.6464` | `0.9977` | `0.1405` | `0.3859` | n/a |
| `Qwen/Qwen2.5-Coder-3B` | fp16 | 6.1 GiB | `0.7096` | `0.9813` | `0.1639` | `0.4250` | n/a |
| `Qwen/Qwen2.5-Coder-7B` | 4-bit NF4 | ~5.5 GiB | `0.6698` | `0.9859` | `0.1850` | `0.4375` | n/a |
| `typst-fim` (1-epoch LoRA) | fp16 | 3.0 GiB | `0.8267` | `1.0000` | `0.2576` | `0.5465` | n/a |
| `typst-fim` (`Q8_0` GGUF) | GGUF | 1,570.3 MiB | `0.8314` | `1.0000` | `0.2553` | `0.5498` | `98.4 ms` |
| `typst-fim` (`Q4_K_M` GGUF) | GGUF | 940.4 MiB | `0.8454` | `1.0000` | `0.2553` | `0.5442` | `99.9 ms` |

Evaluation notes:

- **Comparison against larger generalists.** On the 427 held-out cases, `typst-fim` `Q8_0` at 1.5B parameters beats `Qwen/Qwen2.5-Coder-7B` in 4-bit NF4 by `+0.1616` compile rate with a repository-cluster 95% CI of `[+0.1054, +0.2156]` and McNemar `p = 3.70e-11`, `+0.0703` exact match with a cluster 95% CI of `[+0.0381, +0.1071]` and `p = 1.00e-04`, and `+0.1122` edit similarity. Because `7B` ran in 4-bit NF4 on a 16 GB GPU, `Qwen/Qwen2.5-Coder-3B` fp16 is the largest full-precision baseline, and `typst-fim` `Q8_0` beats it by `+0.1218` compile rate with cluster 95% CI `[+0.0714, +0.1746]` and `+0.0913` exact match with cluster 95% CI `[+0.0575, +0.1287]`. Against its own `Qwen/Qwen2.5-Coder-1.5B` base, it gains `+0.1850` compile rate and `+0.1148` exact match.
- **Vacuous floor and non-vacuous subset.** Deleting the contents of `{}`, `$$`, a `#set` or `#show` rule, or a heading often leaves valid Typst, so predicting `""` compiles on 330 of 427 cases, or `77.28%`, at `0.0000` exact match. On the 97 non-vacuous cases where `""` fails to compile, `typst-fim` reaches `0.7732` compile rate and `0.3505` exact match in fp16, and `0.7732` compile rate and `0.3402` exact match in `Q8_0`, versus `0.5258` and `0.1959` for `Qwen/Qwen2.5-Coder-1.5B`, `0.6289` and `0.2165` for `3B` fp16, and `0.6186` and `0.2784` for `7B` NF4. All three `typst-fim` formats produce non-empty predictions on all 427 cases.
- **Split audit and evaluation bounds.** [typstfim/split.py](typstfim/split.py) normalizes each `typst/packages` entry using its `typst.toml` `repository` URL alongside `TechxGenus/Typst-Train` GitHub URLs. Zero of the 1,999 canonical repository keys overlap across `train`, `val`, and `eval`, and zero packages lacking a repository URL collide with `Typst-Train` repository names across splits. Separate repositories by the same account are not merged, so 21 of 68 repository owners in `eval` also appear in `train`. Generation uses a 64-token cap, while 37 of 427 ground-truth spans exceed 200 characters. Reproduce all split checks and cluster-bootstrapped intervals with [eval/audit_eval.py](eval/audit_eval.py) and inspect [results/eval_audit.json](results/eval_audit.json).
- **Prior-art caveat.** `TechxGenus/Typst-Coder-1.5B` uses `<|im_end|>` as its end-of-sequence token and its Hugging Face card documents chat usage with `apply_chat_template` rather than fill-in-the-middle training. Its row shows off-the-shelf fill-in-the-middle behavior rather than a direct fill-in-the-middle competitor.

Latency measurements come from uncached streaming `/completion` requests against `llama-server` (`llama.cpp` `b12894`, CUDA 12.8) on an RTX 3050 6 GB GPU. At 1,500 prompt tokens, median time to first token is `292.2 ms` for `Q8_0` and `299.1 ms` for `Q4_K_M`.

Use `typst-fim-1.5b-Q8_0.gguf` as the default local model on a 6 GB GPU. It stays under 100 ms median time to first token at 512 tokens and under 300 ms at 1,500 tokens. Pick `typst-fim-1.5b-Q4_K_M.gguf` (940.4 MiB) when memory is tighter or faster decode (`97.4 tok/s` versus `67.1 tok/s`) matters.

See [results/data_audit.md](results/data_audit.md), [results/dataset.md](results/dataset.md), [results/local_benchmarks.md](results/local_benchmarks.md), and [results/eval_audit.json](results/eval_audit.json) for full numbers.

## Sample completions

All five examples below come from `typst-fim-1.5b-Q8_0.gguf` on strictly unseen held-out packages (verified absent from `train` and `val` in [manifests/sources.jsonl](manifests/sources.jsonl)) with greedy decoding.

### Passing completions

**1. `call_args` (`packages/briefs`, exact match, compiles)**

Prefix tail:
```typst
  let marks-default = (pages: "both", stroke: 0.25pt, xdist: 5mm)
  folding-marks = marks-val(
```
Prediction:
```typst
folding-marks, marks-default + (length: 5mm)
```
Suffix head:
```typst
)
  hole-punch-marks = marks-val(hole-punch-marks, marks-default + (length: 7mm))
```

**2. `code_block` (`packages/tieffiction`, exact match, compiles)**

Prefix tail:
```typst
    } else if publisher != none {
      [Publicado por #publisher.]
    } else if year != none {
```
Prediction:
```typst
      [Publicado em #year.]
```

**3. `set_show` (`packages/unofficial-jascome-34j`, exact match, compiles)**

Prefix tail:
```typst
#let red-warn(it) = text(it, fill: rgb(red), weight: "bold")
// リンクを青文字にする
```
Prediction:
```typst
#show link: set text(fill: blue)
```

### Failure cases in `set_show`

`set_show` has the lowest compile rate (`77.14%` fp16 and `Q8_0`) and exact match (`11.43%`). Two common failure modes appear below.

**4. Guessed template function on wildcard import (`packages/minerva-thesis`)**

- Prefix: `#import "@preview/minerva-thesis:0.3.0": *`
- Reference: `#show: extended-abstract.with(language: "nl", ...)`
- Prediction: `#show: minerva-thesis.with(title: "Title", author: "Author", ...)`
- Compiler error: `error: unknown variable: minerva-thesis`
- Cause: the file uses a wildcard import from an unseen package, so the model guessed a template entry point named after the package instead of `extended-abstract`, and the multi-line call hit the 64-token cap before closing `)`.

**5. Hallucinated template arguments and asset paths (`packages/malos-book-style`)**

- Prefix: `#import "@preview/malos-book-style:1.0.1": book`
- Reference: `#show: book.with(subtitle: [Using Malo's Book Style])`
- Prediction: `#show: book.with(title: [Example Book], author: "Malo", date: datetime.today(), cover: image("assets/cover.png"), ...`
- Compiler error: `error: file not found (searched at .../assets/cover.png)`
- Cause: without seeing the unseen package's `lib.typ`, the model invented common template parameters and an unverified local image path.

## Download and serve locally

Download `typst-fim-1.5b-Q8_0.gguf` from [faye1e/typst-fim-1.5b](https://huggingface.co/faye1e/typst-fim-1.5b):

```sh
huggingface-cli download faye1e/typst-fim-1.5b typst-fim-1.5b-Q8_0.gguf --local-dir .
```

Start `llama-server` with an 8,192-token context window so dense Typst files fit, and cap the RAM KV cache on memory-constrained hosts to avoid swap pressure:

```sh
llama-server \
  -m typst-fim-1.5b-Q8_0.gguf \
  -ngl 99 -c 8192 -np 1 --cache-ram 256 --port 8012
```

Format prompts with Qwen2.5-Coder prefix-suffix-middle tokens:

```text
<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>
```

Stop generation on `<|endoftext|>`, `<|file_sep|>`, and `<|fim_pad|>`.

### Editor integration

Connect [Continue](https://docs.continue.dev/) in VS Code or JetBrains to the local `llama-server` instance by adding this block to `~/.continue/config.yaml`:

```yaml
models:
  - name: typst-fim-1.5b-Q8_0
    provider: llama.cpp
    model: typst-fim-1.5b-Q8_0
    apiBase: http://127.0.0.1:8012
    roles:
      - autocomplete
    autocompleteOptions:
      maxPromptTokens: 1500
    defaultCompletionOptions:
      temperature: 0.0
      maxTokens: 64
      stop:
        - "<|endoftext|>"
        - "<|file_sep|>"
        - "<|fim_pad|>"
```

For Neovim with [llama.vim](https://github.com/ggml-org/llama.vim), point the plugin at the same port:

```lua
vim.g.llama_config = {
  endpoint = "http://127.0.0.1:8012/infill",
  n_prefix = 256,
  n_suffix = 64,
  n_predict = 64,
}
```

## Repository layout

- `typstfim/`: dataset helpers for SPDX license parsing, quality checks, Typst span extraction, fill-in-the-middle formatting, MinHash deduplication, and repository-URL group splitting.
- `scripts/`: numbered dataset pipeline scripts from `01_collect.py` through `05_make_eval.py`.
- `train/`: training hyperparameters (`config.yaml`) and standalone LoRA/QLoRA trainer (`train.py`).
- `eval/`: compile-rate, non-empty-rate, exact-match, and edit-similarity metrics (`metrics.py`), standalone evaluation runner (`run_eval.py`), and split-integrity and cluster-bootstrap audit script (`audit_eval.py`).
- `export/`: CPU LoRA merge script (`merge_lora.py`), GGUF quality and latency benchmark (`eval_and_bench_gguf.py`), and `llama.cpp` export steps (`merge_and_gguf.md`).
- `manifests/`: `sources.jsonl` recording source, package version or repository, `repository` URL, canonical `split_key`, SPDX license, character count, SHA-256 hash, and split for all 12,888 kept files.
- `results/`: source audit, dataset summary, benchmark summary, training loss summary (`train_summary.json`), and committed evaluation and audit JSON outputs.
- `tests/`: unit tests for the dataset pipeline and evaluation metrics.

## Tests

Install dependencies with [uv](https://docs.astral.sh/uv/) and run the test suite:

```sh
uv sync
uv run pytest -q
```

If `typst` is installed on your `PATH`, the suite also runs the end-to-end `splice_and_compile` test.

## Rebuild the dataset

The dataset pipeline expects two raw sources under `data/`:

1. A checkout of `typst/packages` at `data/packages`. The training and evaluation corpus in `manifests/sources.jsonl` used commit `c46da27452ad970fbf0c94c2e03dc7ddad16692b`:
   ```sh
   git clone --filter=blob:none https://github.com/typst/packages.git data/packages
   git -C data/packages checkout c46da27452ad970fbf0c94c2e03dc7ddad16692b
   ```
2. `typst_train.json` from [TechxGenus/Typst-Train](https://huggingface.co/datasets/TechxGenus/Typst-Train) saved to `data/prior/typst_train.json`:
   ```sh
   huggingface-cli download --repo-type dataset TechxGenus/Typst-Train typst_train.json --local-dir data/prior
   ```

With Typst `0.15.1` on your `PATH`, run the pipeline to rebuild the compile-filtered datasets and evaluation cases:

```sh
uv run python scripts/01_collect.py
uv run python scripts/02_compile_filter.py --workers 12
uv run python scripts/03_dedup_split.py
uv run python scripts/04_make_fim.py
uv run python scripts/05_make_eval.py --per-category 70
```

## Training, evaluation, and export

Install the optional training dependencies and run the standalone CLI scripts on any CUDA GPU:

```sh
uv sync --extra train
uv run python train/train.py --mode full --output-dir work/train_out
uv run python eval/run_eval.py \
  --models empty,base,base_3b,base_7b,prior,tuned \
  --adapter work/train_out/adapters/full \
  --save-preds work/eval_preds.json \
  --output results/eval_fp16.json
uv run python eval/audit_eval.py \
  --baselines work/eval_preds.json \
  --output results/eval_audit.json
```

Follow [export/merge_and_gguf.md](export/merge_and_gguf.md) to merge a trained LoRA adapter on CPU, convert to GGUF, quantize `Q8_0` and `Q4_K_M`, and benchmark locally.

## License

Code, configuration, and model weights are released under the [Apache-2.0 License](LICENSE). Training files come from permissively licensed Typst packages and repositories listed with their individual SPDX identifiers in [manifests/sources.jsonl](manifests/sources.jsonl).
