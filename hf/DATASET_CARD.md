---
license: apache-2.0
task_categories:
  - token-classification
language:
  - ja
  - zh
  - th
  - de
  - en
tags:
  - subtitles
  - segmentation
  - suber
pretty_name: Cue subtitle break dataset
---

# Cue subtitle break dataset

Pairs of **continuous transcript + timing** and the **gold break positions** a
professional placed, obtained by *inverting* professional SRT/VTT (removing the
breaks; see `cue/invert.py`). Used to train the BreakScorer and to measure the
upper bound of re-segmentation quality (SubER).

## Fields (one row per clip)

| field | notes |
|---|---|
| `id`, `lang`, `norm` | clip id, language, source normative profile (`netflix`/`bbc`/…) |
| `license`, `source` | **per-clip** licence and provenance |
| `redistributable` | whether the transcript text may be redistributed |
| `n_tokens`, `word_id`, `start`, `end` | token count, word grouping, per-token timing (s) |
| `line_break`, `cue_break` | gold labels: 1 if a line/cue break follows that token |
| `text`, `surface` | present **only** when `redistributable=true` |
| `surface_len` | present instead of `surface` for annotation-only rows |

## Licensing & redistribution

Each clip's licence is confirmed and recorded individually. Material that **may
not be redistributed** is included in **annotation-only** form: timing and break
positions are kept, the transcript body (`text`/`surface`) is dropped. No ASR or
translation is performed; inputs are transcripts + timing only. Splits are
labelled so downstream users know which are annotation-only.

## Build

```bash
python scripts/build_dataset.py --manifest <manifest.jsonl> --push-to <org>/cue-breaks
```
