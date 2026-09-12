"""SubER -- the primary metric.

SubER (Subtitle Edit Rate; Wilken, Matusov & Georgakopoulos, IWSLT 2022) scores a
hypothesis subtitling against a reference by edit distance over a token stream in
which the *break markers* -- end-of-line ``<eol>`` and end-of-block ``<eob>`` --
are first-class tokens alongside words, normalised by the number of reference
tokens. Lower is better; 0 is a perfect match.

We do not invent a metric. When the reference ``suber`` package is installed we
delegate to it (:func:`suber_score_reference`). Otherwise we use the
self-contained implementation below, which is faithful in *this project's
regime*: Cue only re-segments -- it never changes the words -- so hypothesis and
reference share an identical word sequence, and TER's word shifting is free.
SubER then reduces exactly to an edit distance over the interleaved
word/break-marker streams, which :func:`suber_score` computes.

Design claim: [SubER] -- this is the headline number Cue must lower vs. baselines.
"""

from __future__ import annotations

from typing import List, Optional

from cue.types import Subtitle, Transcript

EOL = "\x00<eol>"  # sentinels unlikely to collide with real tokens
EOB = "\x00<eob>"


def _ref_stream(tr: Transcript) -> List[str]:
    """Interleave reference words with gold break markers."""
    out: List[str] = []
    toks = tr.tokens
    n = len(toks)
    for i, t in enumerate(toks):
        out.append(t.text)
        if i == n - 1:
            break
        if t.gold_cue_break:
            out.append(EOB)
        elif t.gold_line_break:
            out.append(EOL)
    return out


def _hyp_stream(sub: Subtitle, tr: Transcript) -> List[str]:
    """Interleave hypothesis words with produced break markers.

    Uses the token indices carried by the subtitle so it aligns to the same word
    sequence as the reference.
    """
    n = len(tr.tokens)
    # Build a map: after which token index is there an <eol> / <eob>?
    marks = {}
    for si, seg in enumerate(sub.segments):
        for li, line in enumerate(seg.lines):
            end = line.end
            if end >= n:
                continue
            if li < len(seg.lines) - 1:
                marks[end] = EOL          # line break inside a cue
        if seg.end_tok < n:
            marks[seg.end_tok] = EOB      # cue boundary
    out: List[str] = []
    for i, t in enumerate(tr.tokens):
        out.append(t.text)
        if i == n - 1:
            break
        if (i + 1) in marks:
            out.append(marks[i + 1])
    return out


def _levenshtein(a: List[str], b: List[str]) -> int:
    """Standard word-level Levenshtein edit distance (unit costs)."""
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]


def suber_score(hyp: Subtitle, ref: Transcript) -> float:
    """SubER of a hypothesis re-segmentation against the reference transcript.

    [SubER] Primary metric. Returns edit-rate = edits / (#reference tokens). In
    the equal-words regime this counts exactly the break-marker edits needed to
    turn the hypothesis segmentation into the professional one.
    """
    r = _ref_stream(ref)
    h = _hyp_stream(hyp, ref)
    if not r:
        return 0.0
    edits = _levenshtein(h, r)
    return edits / len(r)


def suber_score_reference(hyp_srt: str, ref_srt: str) -> Optional[float]:
    """Delegate to the installed ``suber`` package (handles timing + word diffs).

    Returns None if the package is unavailable so callers can fall back to
    :func:`suber_score`. This is the preferred path when hypothesis and reference
    words are *not* identical (not our case here, but kept for completeness).
    """
    try:  # pragma: no cover - optional dependency
        from suber import calculate_SubER  # type: ignore
    except Exception:
        return None
    try:  # pragma: no cover - optional dependency
        return float(calculate_SubER(hypothesis=hyp_srt, reference=ref_srt))
    except Exception:
        return None
