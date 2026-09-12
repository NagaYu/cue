"""app.py -- Cue Gradio Space.

Paste an SRT/VTT, pick a normative profile and language, and see the
re-segmentation next to the original, a CPS-over-time heatmap, and the list of
normative violations that Cue removed. Runs with the heuristic scorer by default
so the Space works with no checkpoint; set ``CUE_MODEL`` / ``CUE_ONNX`` env vars
to load the trained BreakScorer.

Demonstrates, interactively: [Compliant] (violation list -> 0 for Cue),
[Robust] (works on no-space languages), [SubER] (natural breaks).
"""

from __future__ import annotations

import os
from typing import List

from cue.baselines import greedy_char_split
from cue.dp import resegment
from cue.invert import invert, parse_subtitle
from cue.metrics.compliance import compliance_rates
from cue.profiles import available_profiles, load_profile
from cue.scorer import load_scorer
from cue.types import Subtitle, to_srt

_SCORER = load_scorer(model_path=os.environ.get("CUE_MODEL"),
                      onnx_path=os.environ.get("CUE_ONNX"))

EXAMPLE_SRT = """1
00:00:00,500 --> 00:00:03,000
今朝はとても早く起きて海岸まで車で行きました。

2
00:00:03,300 --> 00:00:06,200
波がとても大きくてまわりには誰もいませんでした。
"""


def _violations_table(sub: Subtitle, profile) -> str:
    cap = profile.cps_cap(sub.lang)
    rows: List[str] = []
    for i, seg in enumerate(sub.segments, 1):
        problems = []
        if seg.cps > cap:
            problems.append(f"CPS {seg.cps:.1f}>{cap:g}")
        if seg.max_line_len > profile.max_chars_per_line:
            problems.append(f"line {seg.max_line_len}>{profile.max_chars_per_line}")
        if seg.n_lines > profile.max_lines:
            problems.append(f"{seg.n_lines} lines")
        if seg.duration < profile.min_duration:
            problems.append(f"dur {seg.duration:.1f}<{profile.min_duration:g}")
        if seg.duration > profile.max_duration:
            problems.append(f"dur {seg.duration:.1f}>{profile.max_duration:g}")
        if problems:
            rows.append(f"| {i} | {'; '.join(problems)} |")
    if not rows:
        return "**No normative violations.** ✅"
    return "| cue | violation |\n|---|---|\n" + "\n".join(rows)


def _cps_plot(sub: Subtitle, profile):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cap = profile.cps_cap(sub.lang)
    fig, ax = plt.subplots(figsize=(8, 2.4))
    for seg in sub.segments:
        ax.plot([seg.display_start, seg.display_end], [seg.cps, seg.cps], lw=6,
                solid_capstyle="butt", color="#4c72b0")
    ax.axhline(cap, color="#c44e52", ls="--", label=f"cap {cap:g}")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("CPS")
    ax.set_ylim(0, max(cap * 1.4, 1))
    ax.legend(loc="upper right")
    ax.set_title("Reading speed over time")
    fig.tight_layout()
    return fig


def run(subtitle_text, profile_name, lang, show_baseline):
    profile = load_profile(profile_name)
    tr = invert(parse_subtitle(subtitle_text), lang=lang)
    cue = resegment(tr, profile, scorer=_SCORER)

    left = to_srt(greedy_char_split(tr, profile)) if show_baseline else subtitle_text
    right = to_srt(cue)
    table = _violations_table(cue, profile)
    rates = compliance_rates(cue, profile)
    summary = (f"Cue: {len(cue.segments)} cues, "
               f"any-violation rate {rates['any_violation']:.0%} (should be 0)")
    return left, right, table, _cps_plot(cue, profile), summary


def build_demo():  # pragma: no cover - UI wiring
    import gradio as gr

    with gr.Blocks(title="Cue — constraint-satisfying subtitle re-segmentation") as demo:
        gr.Markdown(
            "# Cue\n"
            "Re-segment subtitles so they respect a normative profile **by "
            "construction** while breaking at linguistically natural places. "
            "Paste an SRT/VTT, choose a profile and language."
        )
        with gr.Row():
            profile = gr.Dropdown(available_profiles(), value="netflix", label="Profile")
            lang = gr.Dropdown(["ja", "zh", "th", "de", "en", "fr", "es", "ko"],
                               value="ja", label="Language")
            show_baseline = gr.Checkbox(value=True, label="Left = greedy baseline")
        inp = gr.Textbox(EXAMPLE_SRT, lines=10, label="Input SRT/VTT")
        btn = gr.Button("Re-segment", variant="primary")
        summary = gr.Markdown()
        with gr.Row():
            left = gr.Textbox(label="Original / baseline", lines=16)
            right = gr.Textbox(label="Cue", lines=16)
        table = gr.Markdown(label="Normative violations")
        plot = gr.Plot(label="CPS over time")
        btn.click(run, [inp, profile, lang, show_baseline],
                  [left, right, table, plot, summary])
    return demo


if __name__ == "__main__":  # pragma: no cover
    build_demo().launch()
