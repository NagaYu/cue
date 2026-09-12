"""benchmarks/run_benchmark.py -- the evaluation centrepiece.

Runs the four conditions over a set of inverted professional subtitles and
reports the required metrics per language:

    (A) greedy character split          -- cue.baselines.greedy_char_split
    (B) punctuation-priority rule split  -- cue.baselines.punctuation_split
    (C) large-LLM prompted split         -- read from a cache of LLM outputs
    (D) Cue (model + DP)                 -- cue.dp.resegment

Metrics:
    (1) SubER (primary)
    (2) normative compliance rates (Cue -> 0 by construction)
    (3) linguistic break quality (mid-word / intra-unit rate)
    (4) per-language breakdown (shows A/B collapsing on no-space languages)
    (5) CPU speed per hour of video

Input layout (JSONL manifest), one line per clip::

    {"path": "data/ja/talk01.srt", "lang": "ja", "norm": "netflix"}

Condition C is optional: pass ``--llm-dir DIR`` where ``DIR/<clip>.srt`` holds a
frozen large-LLM segmentation of the same transcript (we never call an LLM at
run time, and never do ASR/translation -- only re-segmentation is evaluated).

Writes ``benchmarks/results.json`` consumed by ``figures/make_figures.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from typing import Dict, List, Optional

from cue.baselines import greedy_char_split, punctuation_split
from cue.dp import ConstraintSolver, resegment
from cue.invert import invert, invert_file, parse_subtitle
from cue.metrics.compliance import aggregate_compliance, compliance_rates
from cue.metrics.linguistic import linguistic_break_quality
from cue.metrics.suber import suber_score
from cue.profiles import load_profile
from cue.scorer import load_scorer
from cue.types import Subtitle, Transcript, to_srt


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _hours_of(tr: Transcript) -> float:
    if not tr.tokens:
        return 0.0
    return (tr.tokens[-1].end - tr.tokens[0].start) / 3600.0


def _subtitle_from_cache(path: str, tr: Transcript) -> Optional[Subtitle]:
    """Load a cached condition-(C) segmentation and align it to ``tr`` tokens.

    The cache is an SRT covering the same words; we re-invert it and read its
    breaks against the shared token stream. Returns None if unavailable.
    """
    if not path or not os.path.exists(path):
        return None
    cached = invert_file(path, lang=tr.lang)
    # Map the cached gold breaks onto a Subtitle over tr's indices by matching
    # cumulative token counts (words identical by construction of the task).
    from cue.types import Line, Segment

    segs: List[Segment] = []
    start = 0
    n = len(tr.tokens)
    for i in range(min(n, len(cached.tokens))):
        if cached.tokens[i].gold_cue_break or i == n - 1:
            end = i + 1
            lines = []
            ls = start
            for k in range(start, end):
                if cached.tokens[k].gold_line_break:
                    lines.append(Line(text=tr.text_of(ls, k + 1), start=ls, end=k + 1))
                    ls = k + 1
            lines.append(Line(text=tr.text_of(ls, end), start=ls, end=end))
            segs.append(Segment(lines=lines, start_tok=start, end_tok=end,
                                display_start=tr.tokens[start].start,
                                display_end=tr.tokens[end - 1].end))
            start = end
    return Subtitle(segments=segs, lang=tr.lang, profile_name="llm")


def evaluate(manifest: str, model_path: Optional[str], onnx_path: Optional[str],
             llm_dir: Optional[str]) -> Dict:
    scorer = load_scorer(model_path=model_path, onnx_path=onnx_path)
    by_lang_cond = defaultdict(lambda: defaultdict(list))  # [lang][cond] -> [scores]
    compliance = defaultdict(lambda: defaultdict(list))
    speed = defaultdict(list)  # [cond] -> [seconds per hour of video]

    with open(manifest, "r", encoding="utf-8") as fh:
        clips = [json.loads(line) for line in fh if line.strip()]

    for clip in clips:
        lang = clip["lang"]
        profile = load_profile(clip.get("norm", "netflix"))
        tr = invert_file(clip["path"], lang=lang, source_norm=clip.get("norm"))
        hours = max(_hours_of(tr), 1e-6)

        conditions = {
            "A_greedy": lambda: greedy_char_split(tr, profile),
            "B_punct": lambda: punctuation_split(tr, profile),
            "D_cue": lambda: resegment(tr, profile, scorer=scorer),
        }
        for cond, fn in conditions.items():
            t0 = time.perf_counter()
            sub = fn()
            dt = time.perf_counter() - t0
            by_lang_cond[lang][cond].append(suber_score(sub, tr))
            compliance[cond][lang].append(compliance_rates(sub, profile))
            ling = linguistic_break_quality(sub, tr)
            by_lang_cond[lang][cond + ":midword"].append(ling["mid_word_rate"])
            by_lang_cond[lang][cond + ":intra"].append(ling["intra_unit_rate"])
            speed[cond].append(dt / hours)

        # Condition C (cached LLM output), if provided.
        if llm_dir:
            cpath = os.path.join(llm_dir, os.path.basename(clip["path"]))
            csub = _subtitle_from_cache(cpath, tr)
            if csub is not None:
                by_lang_cond[lang]["C_llm"].append(suber_score(csub, tr))
                compliance["C_llm"][lang].append(compliance_rates(csub, profile))
                ling = linguistic_break_quality(csub, tr)
                by_lang_cond[lang]["C_llm:midword"].append(ling["mid_word_rate"])
                by_lang_cond[lang]["C_llm:intra"].append(ling["intra_unit_rate"])

    # Aggregate.
    result = {"suber": {}, "midword": {}, "intra": {}, "compliance": {}, "speed": {}}
    for lang, conds in by_lang_cond.items():
        result["suber"][lang] = {c: _mean(v) for c, v in conds.items() if ":" not in c}
        result["midword"][lang] = {c.split(":")[0]: _mean(v) for c, v in conds.items() if c.endswith(":midword")}
        result["intra"][lang] = {c.split(":")[0]: _mean(v) for c, v in conds.items() if c.endswith(":intra")}
    for cond, langs in compliance.items():
        allrates = [r for lst in langs.values() for r in lst]
        result["compliance"][cond] = aggregate_compliance(allrates)
    result["speed"] = {c: _mean(v) for c, v in speed.items()}  # seconds / hour video
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Cue benchmark (A/B/C/D).")
    ap.add_argument("--manifest", required=True, help="JSONL of clips")
    ap.add_argument("--model", default=None)
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--llm-dir", default=None, help="dir of cached condition-C SRTs")
    ap.add_argument("--out", default="benchmarks/results.json")
    args = ap.parse_args(argv)

    result = evaluate(args.manifest, args.model, args.onnx, args.llm_dir)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    # Print the headline table.
    print("SubER (lower is better):")
    for lang, conds in sorted(result["suber"].items()):
        row = "  ".join(f"{c}={v:.3f}" for c, v in sorted(conds.items()))
        print(f"  {lang}: {row}")
    print("\nCompliance any_violation rate:")
    for cond, rates in sorted(result["compliance"].items()):
        print(f"  {cond}: {rates.get('any_violation', 0.0):.3f}")
    print("\nSpeed (s / hour of video):")
    for cond, s in sorted(result["speed"].items()):
        print(f"  {cond}: {s:.2f}")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
