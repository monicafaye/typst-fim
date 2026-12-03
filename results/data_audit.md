# Data audit and base model selection

Date: 2026-11-28. These measurements come from compile sampling with Typst `0.15.1` and metadata checks against `typst/packages` and the Hugging Face API.

## Compile sampling

| Sample | Files | Pass rate | Mean time per file |
| --- | ---: | ---: | ---: |
| `typst/typst` repository (tests and docs) | 100 | 8.0% | 0.04 s |
| `typst/packages`, all versions, root set to `preview` | 200 | 87.5% | 0.50 s |

Key observations:

- `typst/typst` test files are fragments that depend on the test harness, and docs require special inputs. The training pipeline excludes `typst/typst`.
- Package files import root-absolute paths such as `/src/vector.typ` that resolve against the package directory. Passing each package version directory as `--root` fixes the root-path failures seen during initial sampling.
- Median compile time on packages is 0.03 s, with a 95th percentile of 2.3 s.
- Keeping only files that compile with `typst compile` leaves roughly 60 MB of clean Typst code from packages alone, so a partial syntax-only tier is unnecessary.

## Raw source volume

`typst/packages`, latest version of each package only:

| Measure | Value |
| --- | --- |
| Packages | 1,785 |
| `.typ` files | 14,614 (85.2 MB) |
| Allowlisted by SPDX | 1,592 packages, 12,973 files, 71.3 MB |
| Largest license | MIT, 10,617 files, 61.0 MB |
| Dropped | GPL, LGPL, EUPL, LPPL, and `X AND <non-allowlisted>` expressions |

`TechxGenus/Typst-Train`, Typst files only:

| Measure | Value |
| --- | --- |
| Typst files | 18,550 (107.5 MB) from 2,616 repositories |
| Files with an empty license field | 9,288 |
| Allowlisted by license field | 7,582 files, 26.9 MB, 1,006 repositories |

Before compile filtering, deduplication, and size caps, the two sources provide about 98 MB of permissively licensed Typst text. `Typst-Train` includes individual files up to 1.07 MB and records raw GitHub `main` URLs rather than pinned commits, so the pipeline enforces a 200,000-character per-file cap and prioritizes `typst/packages` during deduplication.

## Prior art audit

Verified through the Hugging Face API:

| Artifact | Notes |
| --- | --- |
| `TechxGenus/Typst-Coder-1.5B` | Apache-2.0, based on `Yi-Coder-1.5B`. |
| `TechxGenus/Typst-Train` | Dataset card states Apache-2.0, while individual files carry mixed licenses. |
| `TechxGenus/Typst-Test` | 1,000 files across 572 repositories, 549 of which also appear in `TechxGenus/Typst-Train`. |
| `Qwen/Qwen2.5-Coder-1.5B` | Apache-2.0. |

Because `TechxGenus/Typst-Test` overlaps heavily with `TechxGenus/Typst-Train` at the repository level and omits compile verification, `typst-fim` uses disjoint group-level splits and compile-checked evaluation.

## Base model selection

The `Qwen/Qwen2.5-Coder-1.5B` tokenizer defines native fill-in-the-middle tokens `<|fim_prefix|>` (`151659`), `<|fim_middle|>` (`151660`), `<|fim_suffix|>` (`151661`), and `<|fim_pad|>` (`151662`), and a 1.5B parameter model fits comfortably in 6 GB of VRAM when quantized to `Q8_0` or `Q4_K_M`.
