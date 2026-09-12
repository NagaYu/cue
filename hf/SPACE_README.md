---
title: Cue Subtitle Re-segmenter
emoji: 🎬
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: apache-2.0
---

# Cue — subtitle re-segmenter (Space)

Paste an SRT/VTT, choose a normative profile (`netflix` / `bbc` / custom) and a
language, and see:

* the **re-segmentation** beside the original / greedy baseline,
* a **CPS-over-time** plot, and
* the list of **normative violations Cue removed** (→ 0 by construction).

Runs with the heuristic BreakScorer by default. To load the trained model, set
the Space secrets/vars `CUE_MODEL` (HF model id or path) and optionally
`CUE_ONNX`.

To deploy: put `app.py`, the `cue/` package, `requirements.txt`, and this file
(renamed `README.md`) in the Space repo. For no-space-language quality, the
segmenter extras (`fugashi`, `unidic-lite`, `jieba`, `pythainlp`) are included in
`requirements.txt`.
