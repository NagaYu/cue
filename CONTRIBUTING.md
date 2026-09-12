# Contributing to Cue

Thanks for your interest! Cue is a research/engineering project for
constraint-satisfying subtitle re-segmentation.

## Development setup

```bash
git clone https://github.com/NagaYu/cue
cd cue
pip install -e ".[dev]"       # core + pytest; add ,seg for no-space segmenters
pytest -q
```

The core library (`cue/`) has **no required dependencies** — the CLI and the full
test suite run on the standard library alone. Heavy pieces (model, dataset,
export, plots) live behind optional extras: `model`, `data`, `export`, `eval`,
`seg`, `suber`, `app`.

## Ground rules

- **No ASR, no translation.** Cue is a post stage over transcript + timing.
- **Don't invent metrics.** SubER is the primary metric.
- **Hard constraints are structural.** Anything that must always hold (line
  length, line count, CPS, display duration) belongs in the DP's feasibility
  test in `cue/dp.py`, never as a soft penalty.
- **Every function's docstring names the claim it supports:** `[SubER]`,
  `[Compliant]`, `[Robust]`, or `[Speed]`.
- **Profiles, not opinions.** Normative rules differ by organisation; add them as
  a `ProfileConfig`, don't hard-code a single "correct" style.

## Tests

New behaviour needs a test. The suite already asserts: hard constraints always
hold, inversion round-trips, the oracle DP recovers gold, no mid-word breaks in
Japanese, borrowing time improves density, and Cue beats greedy on SubER.

## PRs

Keep PRs focused, run `pytest` first, and describe which claim your change
affects.
