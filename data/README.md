# Data & licensing

**The `sample/` clips are short, synthetic examples** written for this repository
so the pipeline (`build_dataset.py` → benchmark → figures) runs end to end. They
are covered by the repository's proprietary licence (see [`LICENSE`](../LICENSE))
and are **not** drawn from any third-party subtitle track.

## Collecting real material (what `scripts/build_dataset.py` expects)

1. **Confirm the licence of every source individually.** Candidate sources:
   public-lecture videos with published terms, government/public-body releases,
   Creative-Commons channels. Record the licence per clip in the manifest.
2. **Redistribution:** for material we may redistribute, we publish the text.
   For material we may **not** redistribute, we publish **only the annotations**
   — the timing and the break positions (token offsets), never the transcript
   body — and the dataset card says so per split.
3. **Inputs are transcripts + timing only.** Cue does no ASR and no translation;
   it consumes an existing transcript with word/character timing and re-segments
   it. Word-level timing, when not present in the source, is interpolated within
   each cue by character count (see `cue/invert.py`).

## Manifest format (JSONL)

```json
{"path": "data/xx/clip.srt", "lang": "ja", "norm": "netflix",
 "license": "CC-BY-4.0", "source": "https://…", "redistributable": true}
```

`redistributable: false` clips are exported by `build_dataset.py` in
annotation-only form.
