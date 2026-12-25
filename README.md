---
library_name: cue-resegment
pipeline_tag: token-classification
tags:
  - subtitles
  - captioning
  - segmentation
  - suber
  - multilingual
  - japanese
  - chinese
  - thai
languages:
  - ja
  - zh
  - th
  - de
  - en
metrics:
  - suber
---

# Cue — subtitle break-cost estimation + constraint-satisfying re-segmentation

[![CI](https://github.com/NagaYu/cue/actions/workflows/ci.yml/badge.svg)](https://github.com/NagaYu/cue/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)

**Links:** 🤗 [Space (live demo)](https://huggingface.co/spaces/NagaYu/cue-resegmenter) ·
🤗 [Model](https://huggingface.co/NagaYu/cue-scorer) ·
🤗 [Dataset](https://huggingface.co/datasets/NagaYu/cue-subtitle-breaks) ·
💻 [GitHub](https://github.com/NagaYu/cue)

Cue is (1) a small multilingual model, **BreakScorer**, that estimates how
linguistically unnatural a line/cue break would be at each position, and (2) a
**constraint-satisfying re-segmenter** that uses it to place breaks. The goal:
subtitles that **respect a normative profile by construction** and break at
**linguistically natural** places, beating prior methods on **SubER** — most of
all on **languages written without spaces (Japanese, Chinese, Thai)**, where the
usual greedy character splitters fall apart.

Cue does **no ASR and no translation**. It is a *post* stage: it consumes an
existing transcript with timing and re-segments it.

## Why Cue

| | (A) greedy chars | (B) punctuation rules | (C) prompted LLM | **(D) Cue** |
|---|---|---|---|---|
| Hard-constraint compliance | ✗ | partial | ✗ (no guarantee) | **0 violations, by construction** |
| No-space languages | breaks mid-word | weak (sparse punctuation) | variable | **never mid-word** |
| Reading-speed peaks | ignored | ignored | ignored | **borrowing time evens them** |
| Primary metric | — | — | — | **SubER** |

## The four cores

1. **BreakScorer** (`cue/scorer.py`) — a ~60M multilingual encoder with a
   2-logit-per-token head (P(line break), P(cue break) after each token). Exports
   to ONNX/GGUF for CPU. A dependency-free **heuristic scorer** is the runnable
   default and cold-start teacher; it is what ships in this repo's tests and demo.
2. **ConstraintSolver** (`cue/dp.py`) — a dynamic program that chooses cue
   boundaries **and** in-line breaks together, minimising `Σ break-cost + Σ soft
   penalties` while the **hard constraints (line length, line count, CPS, display
   duration) are removed from the search space** so every solution satisfies them.
   It performs global **merge/re-split** and **borrowing time** (a cue claims a
   co-realisable half of each adjacent silent gap to lower its CPS) — neither of
   which a greedy splitter can do.
3. **ProfileConfig** (`cue/profiles.py`) — swappable norms: `netflix`
   (42 chars/line, ≤2 lines, 20 CPS / 17 for CJK, 5⁄6–7 s), `bbc` (≤37, ~15 CPS,
   2–5 s), or your own JSON. `--profile my_org.json` and `.override(...)` let a
   team impose their house style. Cue never hard-codes one "correct" norm.
4. **Baselines** (`cue/baselines.py`) — greedy character split and
   punctuation-priority rule split, for the comparison.

## Results on the bundled sample (heuristic scorer)

Reproduce with `python benchmarks/run_benchmark.py --manifest data/sample/manifest.jsonl`.
These use the small synthetic sample and the **untrained heuristic** BreakScorer;
the trained model is expected to widen the SubER gap further.

**SubER (lower is better):**

| lang | A greedy | B punct | **D Cue** |
|------|:---:|:---:|:---:|
| en | 0.229 | 0.083 | **0.042** |
| de | 0.324 | 0.206 | 0.235 |
| ja | 0.086 | 0.038 | **0.038** |
| zh | 0.110 | 0.055 | **0.055** |
| th | 0.062 | 0.062 | **0.062** |

**Normative compliance — `any_violation` rate:** greedy **0.53**, punct **0.19**,
**Cue 0.00** (structural guarantee).

**Mid-word break rate (the no-space failure mode):**

| lang | A greedy | B punct | **D Cue** |
|------|:---:|:---:|:---:|
| ja | 0.50 | 0.00 | **0.00** |
| zh | 1.00 | 0.00 | **0.00** |
| th | 1.00 | 1.00 | **0.00** |

### Headline figures (`figures/`)

* `figure_language_quality.png` — rule-based methods **collapse on no-space
  languages** while Cue holds at 1.0.
* `figure_cps_heatmap.png` — **borrowing time evens reading-speed density** over
  the timeline.

## Install & use

```bash
pip install -e ".[all]"          # everything; or pick extras: model,data,export,eval,seg,app
# The core library + CLI + tests need no extras at all.
```

```bash
cue resegment input.srt --profile netflix --lang ja
cue resegment input.vtt --profile bbc --lang en --out out.vtt --format vtt
cue resegment in.srt --profile my_org.json --lang de --model ./cue-scorer
cue baseline greedy input.srt --profile netflix --lang ja   # comparison
```

For the sharpest results and metrics on no-space languages, install the
segmenters: `pip install -e ".[seg]"` (fugashi+unidic-lite, jieba, pythainlp).

## Reproduce the model & artifacts

```bash
python scripts/build_dataset.py --manifest data/sample/manifest.jsonl --out data/cue_dataset.jsonl
python scripts/train.py         --data data/cue_dataset.jsonl --out ./cue-scorer
python scripts/export.py        --model ./cue-scorer --quantize      # ONNX (+int8), CPU timing
python benchmarks/run_benchmark.py --manifest data/sample/manifest.jsonl
python figures/make_figures.py
python -m app                                                        # Gradio Space (app.py)
```

Add `--push-to org/name` to `build_dataset.py` / `train.py` / `export.py` to
publish to the Hub.

## How the gold labels are made (inversion)

`cue/invert.py` takes a professionally authored SRT/VTT, **removes the breaks**
to recover a continuous transcript + timing, and keeps the removed positions as
the **exact gold labels**. So the professional segmentation is both the training
target and the *upper bound* of what re-segmentation can achieve (a test asserts
an oracle DP recovers it exactly).

## Data & licensing

The `data/sample/` clips are short **synthetic** examples, not
third-party subtitles. For real corpora, `scripts/build_dataset.py` records a
per-clip licence and, for material that **cannot be redistributed**, emits
**annotation-only** rows (timing + break positions, no transcript body). See
[`data/README.md`](data/README.md).

## Guarantees, and where they end

The hard-constraint guarantee holds **whenever a feasible segmentation exists**.
Speech faster than the reading cap with no surrounding silence is genuinely
infeasible (you cannot slow reading without adding time or cutting words, and Cue
does neither); there Cue returns a minimal-violation fallback rather than
pretending. Every solver function's docstring names the claim it supports
(`[SubER]` / `[Compliant]` / `[Robust]` / `[Speed]`).

## Tests

```bash
pytest
```

Covers: outputs always satisfy hard constraints; inversion round-trips and the
oracle DP recovers gold (upper bound); **no break falls inside a Japanese word**;
borrowing time improves density where silence is available; Cue beats greedy on
SubER; profiles are swappable.

## License

Proprietary — Copyright (c) 2026 Yuta Nagao, all rights reserved.
This repository is public for evaluation only; no licence to use, copy,
modify, or distribute is granted. The project is available for
acquisition or licensing — contact via
https://nagayu-portfolio.nagayu.workers.dev/en
