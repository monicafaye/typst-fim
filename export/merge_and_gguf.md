# Merge LoRA, convert to GGUF, and benchmark locally

Pre-exported `Q8_0` and `Q4_K_M` GGUF files, merged fp16 weights, and the `adapters_full/` LoRA adapter are hosted at [huggingface.co/faye1e/typst-fim-1.5b](https://huggingface.co/faye1e/typst-fim-1.5b). Run the steps below only if you want to reproduce the export from a trained adapter after it passes the evaluation gate in `results/eval_fp16.json`.

## 1. Merge the LoRA adapter in fp16

`export/merge_lora.py` merges an adapter directory or `.tar.gz` archive into `Qwen/Qwen2.5-Coder-1.5B` in fp16 on CPU using the `export` extra in `pyproject.toml`:

```sh
uv sync --extra export
uv run python export/merge_lora.py \
  --adapter work/adapters/full \
  --output work/export/merged-fp16
```

To avoid downloading CUDA PyTorch wheels on a CPU-only machine, pass `--extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match` to `uv sync --extra export`.

## 2. Build or install `llama.cpp`

Build `llama-quantize`, `llama-server`, and `llama-bench` with CUDA enabled:

```sh
git clone --depth 1 https://github.com/ggml-org/llama.cpp work/llama.cpp
cmake -S work/llama.cpp -B work/llama.cpp/build -DGGML_CUDA=ON
cmake --build work/llama.cpp/build --config Release -j --target llama-quantize llama-server llama-bench
```

Alternatively, download prebuilt release binaries (such as `b12894`) from [ggml-org/llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) and sparse-checkout `convert_hf_to_gguf.py`, `conversion/`, and `gguf-py`.

## 3. Convert to GGUF and quantize

```sh
uv run --python 3.12 \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match \
  --with ./work/llama.cpp/gguf-py \
  --with torch --with numpy --with sentencepiece --with transformers --with safetensors --with mistral-common \
  python work/llama.cpp/convert_hf_to_gguf.py \
    work/export/merged-fp16 \
    --outfile work/export/typst-fim-1.5b-f16.gguf \
    --outtype f16

llama-quantize work/export/typst-fim-1.5b-f16.gguf work/export/typst-fim-1.5b-Q8_0.gguf Q8_0
llama-quantize work/export/typst-fim-1.5b-f16.gguf work/export/typst-fim-1.5b-Q4_K_M.gguf Q4_K_M
```

## 4. Evaluate GGUF quality and measure local latency

Run `llama-bench` on the local GPU:

```sh
llama-bench \
  -m work/export/typst-fim-1.5b-Q4_K_M.gguf \
  -m work/export/typst-fim-1.5b-Q8_0.gguf \
  -p 512,1500 -n 64,128 -ngl 99 -r 5 -o md
```

Evaluate on all 427 held-out cases and measure streaming HTTP time to first token on 512-token and 1,500-token Typst FIM prompts:

```sh
uv run python export/eval_and_bench_gguf.py \
  --model work/export/typst-fim-1.5b-Q8_0.gguf \
  --name Q8_0 \
  --output results/eval_gguf_Q8_0.json
```

Start the local server directly for editor FIM completions (pass `-c 8192` so dense Typst files fit, and `--cache-ram 256` or `--cache-ram 0` on memory-constrained hosts so the default 8 GiB RAM KV cache does not trigger swap):

```sh
llama-server \
  -m work/export/typst-fim-1.5b-Q8_0.gguf \
  -ngl 99 -c 8192 -np 1 --cache-ram 256 --port 8012
```
