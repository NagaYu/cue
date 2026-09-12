"""figures/make_figures.py -- the two headline figures.

1. ``figure_language_quality.png`` -- grouped bars, per language, of linguistic
   break quality (1 - intra-unit break rate; higher is better). The point: the
   rule-based methods (A greedy, B punctuation) **collapse on the no-space
   languages** (ja/zh/th) while Cue (D) holds up. Reads ``benchmarks/results.json``.

2. ``figure_cps_heatmap.png`` -- a CPS timeline heatmap for one dense clip, with
   and without borrowing time, showing that borrowing **evens out reading-speed
   density** over time (peaks pulled below the cap). Recomputed live so the
   effect is exact.

Requires matplotlib + numpy (``pip install cue-resegment[eval]``).
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

from cue.dp import resegment
from cue.invert import invert_file
from cue.profiles import load_profile

LANG_ORDER = ["en", "de", "ja", "zh", "th"]
NO_SPACE = {"ja", "zh", "th"}
COND_LABELS = {"A_greedy": "A greedy", "B_punct": "B punct", "C_llm": "C LLM", "D_cue": "D Cue (ours)"}
COND_COLORS = {"A_greedy": "#c44e52", "B_punct": "#dd8452", "C_llm": "#8c8c8c", "D_cue": "#4c72b0"}


def figure_language_quality(results: Dict, out: str):
    import matplotlib.pyplot as plt
    import numpy as np

    intra = results["intra"]
    langs = [l for l in LANG_ORDER if l in intra] + [l for l in intra if l not in LANG_ORDER]
    conds = [c for c in ["A_greedy", "B_punct", "C_llm", "D_cue"]
             if any(c in intra[l] for l in langs)]

    x = np.arange(len(langs))
    width = 0.8 / max(1, len(conds))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, cond in enumerate(conds):
        quality = [1.0 - intra.get(l, {}).get(cond, 0.0) for l in langs]
        ax.bar(x + k * width, quality, width, label=COND_LABELS.get(cond, cond),
               color=COND_COLORS.get(cond))
    ax.set_xticks(x + width * (len(conds) - 1) / 2)
    ax.set_xticklabels([f"{l}\n(no-space)" if l in NO_SPACE else l for l in langs])
    ax.set_ylabel("linguistic break quality  (1 − intra-unit rate)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Rule-based methods collapse on no-space languages; Cue holds up")
    ax.axvspan(-0.5, -0.5, alpha=0)  # no-op to keep layout stable
    ax.legend(loc="lower left", ncol=len(conds))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def figure_cps_heatmap(clip: str, lang: str, norm: str, out: str, resolution: float = 0.5):
    import matplotlib.pyplot as plt
    import numpy as np

    profile = load_profile(norm)
    tr = invert_file(clip, lang=lang)
    cap = profile.cps_cap(lang)

    def cps_timeline(sub):
        t_end = max(seg.display_end for seg in sub.segments)
        n_bins = max(1, int(np.ceil(t_end / resolution)))
        series = np.full(n_bins, np.nan)
        for seg in sub.segments:
            b0 = int(seg.display_start / resolution)
            b1 = max(b0 + 1, int(np.ceil(seg.display_end / resolution)))
            for b in range(b0, min(b1, n_bins)):
                series[b] = seg.cps
        return series

    with_borrow = cps_timeline(resegment(tr, profile, allow_borrow=True))
    without = cps_timeline(resegment(tr, profile, allow_borrow=False))
    width = max(len(with_borrow), len(without))

    def pad(a):
        out = np.full(width, np.nan)
        out[: len(a)] = a
        return out

    mat = np.vstack([pad(without), pad(with_borrow)])
    fig, ax = plt.subplots(figsize=(10, 2.6))
    im = ax.imshow(mat, aspect="auto", cmap="magma", vmin=0, vmax=max(cap * 1.6, np.nanmax(mat)))
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["no borrow", "borrow"])
    ax.set_xlabel(f"time  ({resolution:g}s per cell)")
    ax.set_title(f"CPS over time ({lang}, cap={cap:g}) — borrowing time evens the density")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("CPS")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Render Cue's headline figures.")
    ap.add_argument("--results", default="benchmarks/results.json")
    ap.add_argument("--heatmap-clip", default="data/sample/ja_netflix.srt")
    ap.add_argument("--heatmap-lang", default="ja")
    ap.add_argument("--heatmap-norm", default="netflix")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args(argv)

    os.makedirs(args.outdir, exist_ok=True)
    if os.path.exists(args.results):
        with open(args.results, encoding="utf-8") as fh:
            results = json.load(fh)
        figure_language_quality(results, os.path.join(args.outdir, "figure_language_quality.png"))
    else:
        print(f"(skip language figure: {args.results} not found — run benchmarks first)")

    figure_cps_heatmap(args.heatmap_clip, args.heatmap_lang, args.heatmap_norm,
                       os.path.join(args.outdir, "figure_cps_heatmap.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
