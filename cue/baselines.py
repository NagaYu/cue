"""baselines.py -- comparison methods.

Two standard re-segmenters, used only for evaluation contrast:

* :func:`greedy_char_split` (condition A) -- fill lines to the character limit and
  wrap; the default behaviour of many subtitling tools. It ignores linguistics
  and, in no-space languages, cheerfully cuts words in half. This is the method
  Cue is meant to beat, especially on Japanese/Chinese.
* :func:`punctuation_split` (condition B) -- prefer to break at punctuation and
  connectives, else fall back to length. Better than greedy on spaced languages,
  but weak where punctuation is sparse.

Neither structurally enforces CPS or duration, so their compliance rates expose
what Cue guarantees. (A large-LLM-prompted baseline, condition C, is produced by
``benchmarks/`` via an external call, not here.) Design claim: [SubER] contrast.
"""

from __future__ import annotations

from typing import List, Optional

from cue.profiles import ProfileConfig
from cue.scorer import SENTENCE_END, CLAUSE_MARK
from cue.types import Line, Segment, Subtitle, Transcript, NO_SPACE_LANGS


def _window(tr: Transcript, i: int, j: int):
    """Raw core-span display window (baselines do not borrow time)."""
    return tr.tokens[i].start, tr.tokens[j - 1].end


def _emit(tr: Transcript, i: int, line_spans: List[tuple]) -> Segment:
    j = line_spans[-1][1]
    lines = [Line(text=tr.text_of(a, b), start=a, end=b) for (a, b) in line_spans]
    ds, de = _window(tr, i, j)
    return Segment(lines=lines, start_tok=i, end_tok=j, display_start=ds, display_end=de)


def greedy_char_split(tr: Transcript, profile: ProfileConfig) -> Subtitle:
    """Condition A: fill to the character limit, wrap, and start a new cue after
    ``max_lines`` lines.

    [SubER] Contrast method. It respects only ``max_chars_per_line`` and
    ``max_lines``; it does not consult break costs, so on no-space languages it
    routinely splits inside a word (which the linguistic-quality metric and the
    Japanese mid-word test then reveal).
    """
    L = profile.max_chars_per_line
    ML = profile.max_lines
    n = len(tr.tokens)
    segments: List[Segment] = []

    i = 0
    while i < n:
        cue_lines: List[tuple] = []
        line_start = i
        k = i
        while k < n:
            # extend current line while it fits
            if tr.char_len(line_start, k + 1) <= L:
                k += 1
                continue
            # current line is [line_start, k); close it
            if k == line_start:  # single token longer than L (pathological)
                k += 1
            cue_lines.append((line_start, k))
            line_start = k
            if len(cue_lines) >= ML:
                break
        else:
            # ran off the end
            if line_start < n:
                cue_lines.append((line_start, n))
            k = n
        if len(cue_lines) < ML and line_start < k:
            cue_lines.append((line_start, k))
        if not cue_lines:
            cue_lines = [(i, min(n, i + L))]
            k = cue_lines[-1][1]
        segments.append(_emit(tr, i, cue_lines))
        i = cue_lines[-1][1]
    return Subtitle(segments=segments, lang=tr.lang, profile_name=profile.name)


def punctuation_split(tr: Transcript, profile: ProfileConfig) -> Subtitle:
    """Condition B: break preferentially at punctuation / connectives.

    Ends a cue at sentence-final punctuation, breaks a line at clause
    punctuation, and otherwise wraps at the last seen punctuation before the
    length limit (falling back to a hard wrap). [SubER] Contrast method; stronger
    than greedy on spaced text, weaker where punctuation is sparse (many no-space
    subtitles), which the per-language breakdown shows.
    """
    L = profile.max_chars_per_line
    ML = profile.max_lines
    n = len(tr.tokens)
    segments: List[Segment] = []

    i = 0
    while i < n:
        cue_lines: List[tuple] = []
        line_start = i
        last_punct = -1  # last position (before-index) with clause/sentence mark
        k = i
        cue_done = False
        while k < n and not cue_done:
            tok = tr.tokens[k]
            ends_sentence = tok.text and tok.text[-1] in SENTENCE_END
            ends_clause = tok.text and tok.text[-1] in CLAUSE_MARK
            over = tr.char_len(line_start, k + 1) > L
            if over:
                # must wrap; prefer last punctuation, else hard wrap at k
                cut = last_punct if last_punct > line_start else k
                if cut <= line_start:
                    cut = k if k > line_start else line_start + 1
                cue_lines.append((line_start, cut))
                line_start = cut
                last_punct = -1
                if len(cue_lines) >= ML:
                    cue_done = True
                    k = line_start
                    break
                continue
            if ends_clause or ends_sentence:
                last_punct = k + 1
            k += 1
            if ends_sentence and tr.char_len(line_start, k) <= L:
                cue_lines.append((line_start, k))
                cue_done = True
                break
        if not cue_done:
            if line_start < k:
                cue_lines.append((line_start, k if k <= n else n))
        if not cue_lines:
            cue_lines = [(i, min(n, i + L))]
            k = cue_lines[-1][1]
        segments.append(_emit(tr, i, cue_lines))
        i = cue_lines[-1][1]
    return Subtitle(segments=segments, lang=tr.lang, profile_name=profile.name)


BASELINES = {
    "greedy": greedy_char_split,
    "punct": punctuation_split,
}


def run_baseline(name: str, tr: Transcript, profile: ProfileConfig) -> Subtitle:
    return BASELINES[name](tr, profile)
