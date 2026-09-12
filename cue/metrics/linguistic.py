"""Linguistic break quality.

Measures how often breaks land *inside* a linguistic unit -- the failure mode we
care about. Two rates, computed from objective signals (word segmentation and
punctuation), independent of Cue's own model so the comparison is fair:

* ``mid_word_rate`` -- fraction of breaks that fall inside a word. For no-space
  languages (Japanese/Chinese/Thai) this is the "cut in the middle of a word"
  rate that greedy character splitting inflates; the Japanese test asserts Cue
  keeps it at 0.
* ``intra_unit_rate`` -- fraction of breaks inside a broader syntactic unit
  (mid-word, or stranding a function word, or splitting off leading punctuation).

Design claim: [Robust].
"""

from __future__ import annotations

from typing import Dict, List

from cue.scorer import CLAUSE_MARK, SENTENCE_END, EN_FUNCTION, JA_PARTICLES
from cue.types import NO_SPACE_LANGS, Subtitle, Transcript


def _break_positions(sub: Subtitle, n: int) -> List[int]:
    """All non-trivial break positions (token before-indices) in a subtitle."""
    pos: List[int] = []
    for seg in sub.segments:
        for li, line in enumerate(seg.lines):
            if li < len(seg.lines) - 1 and 0 < line.end < n:
                pos.append(line.end)          # in-cue line break
        if 0 < seg.end_tok < n:
            pos.append(seg.end_tok)           # cue boundary
    return pos


def linguistic_break_quality(sub: Subtitle, tr: Transcript) -> Dict[str, float]:
    """Return ``{"mid_word_rate", "intra_unit_rate", "n_breaks"}``.

    [Robust] Both rates should be near 0 for Cue and markedly higher for greedy
    splitting on no-space languages.
    """
    n = len(tr.tokens)
    positions = _break_positions(sub, n)
    if not positions:
        return {"mid_word_rate": 0.0, "intra_unit_rate": 0.0, "n_breaks": 0}

    no_space = tr.lang in NO_SPACE_LANGS
    mid = 0
    intra = 0
    for p in positions:
        is_mid = tr.is_mid_word(p)
        if is_mid:
            mid += 1
            intra += 1
            continue
        if _strands_unit(tr, p, no_space):
            intra += 1

    n_b = len(positions)
    return {
        "mid_word_rate": mid / n_b,
        "intra_unit_rate": intra / n_b,
        "n_breaks": n_b,
    }


def _strands_unit(tr: Transcript, p: int, no_space: bool) -> bool:
    """Heuristic: does a break before token ``p`` split a syntactic unit?"""
    prev = tr.tokens[p - 1].text
    nxt = tr.tokens[p].text
    first = nxt[0] if nxt else ""
    # Stranding leading punctuation at line start.
    if first in SENTENCE_END or first in CLAUSE_MARK:
        return True
    if no_space:
        left = "".join(t.text for t in tr.tokens[max(0, p - 3):p])
        right = "".join(t.text for t in tr.tokens[p:p + 3])
        # Breaking right before a trailing particle strands it.
        if any(right.startswith(part) for part in JA_PARTICLES):
            return True
        return False
    # Spaced: stranding a function word at line end.
    pw = prev.strip(".,;:!?\"'()[]").lower()
    return pw in EN_FUNCTION
