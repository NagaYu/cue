---
license: apache-2.0
library_name: cue-resegment
pipeline_tag: token-classification
tags:
  - subtitles
  - captioning
  - segmentation
  - suber
  - multilingual
language:
  - ja
  - zh
  - th
  - de
  - en
base_model: microsoft/Multilingual-MiniLM-L12-H384
---

# Cue BreakScorer (v0.1 — proof of concept)

**BreakScorer** scores, for every position in a transcript, how *linguistically
unnatural* a line break and a cue boundary would be there. It is the model half
of [Cue](https://github.com/NagaYu/cue), a constraint-satisfying subtitle
re-segmenter (the other half is a dynamic program that turns these scores into
breaks while guaranteeing a normative profile by construction).

> ⚠️ **This is a v0.1 proof-of-concept checkpoint, trained on a tiny synthetic
> sample (5 clips, one per language).** It demonstrates the training → export →
> inference path end to end; it is **not** a production model. For robust results
> today, Cue also ships a dependency-free heuristic scorer and falls back to it
> automatically. A production checkpoint needs a real, licence-checked corpus
> (see the [dataset](https://huggingface.co/datasets/NagaYu/cue-subtitle-breaks)
> and `scripts/build_dataset.py`).

## What it does

- Input: a transcript's tokens (words for spaced languages; characters grouped
  into words for **no-space** languages — Japanese, Chinese, Thai).
- Output: two logits per token → `P(line break)`, `P(cue break)` for the gap
  after that token. Cue turns `-log P` into a break cost for its DP.
- **No ASR, no translation.** BreakScorer is a post stage over transcript+timing.

## Architecture & size

- Encoder: `microsoft/Multilingual-MiniLM-L12-H384` + a 2-logit token head.
- **~118M parameters** as trained (the multilingual vocab embedding dominates).
  The ~60M, CPU-friendly target is reached via distillation / int8 export; an
  **int8 ONNX** graph is included and runs at roughly **~2 s of scoring per hour
  of video on CPU** in our measurement.

## Files

| file | use |
|---|---|
| `model.safetensors`, `config.json`, `tokenizer.*` | PyTorch encoder |
| `break_head.pt` | the 2-logit break head (loaded on top of the encoder) |
| `onnx/cue_scorer.int8.onnx` | int8 CPU inference graph |

## Usage

```bash
pip install "cue-resegment[model,export] @ git+https://github.com/NagaYu/cue"
```

```python
from cue.scorer import load_scorer
from cue.invert import invert_file
from cue.dp import resegment
from cue.profiles import load_profile

scorer = load_scorer(model_path="NagaYu/cue-scorer")          # PyTorch head path
tr  = invert_file("input.srt", lang="ja")
sub = resegment(tr, load_profile("netflix"), scorer=scorer)   # compliant by construction
```

Or the CLI: `cue resegment input.srt --profile netflix --lang ja --model NagaYu/cue-scorer`.

## Evaluation

Primary metric is **SubER**. On the bundled sample with the heuristic scorer, Cue
matches or beats rule baselines on SubER, is the only method with **0 normative
violations**, and keeps the **mid-word break rate at 0** on no-space languages
where greedy splitting collapses. See the repo's `benchmarks/` and `figures/`.
Numbers for this checkpoint specifically are indicative only, given the tiny
training set.

## Limitations

- Trained on synthetic sample data → do not rely on its scores in production.
- The hard-constraint guarantee comes from Cue's DP, **not** from this model; the
  model only shapes *where*, among admissible options, breaks land.

## License

Apache-2.0. Base model © Microsoft, MIT-licensed.
