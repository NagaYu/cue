"""Shared test builders."""

from __future__ import annotations

from typing import List, Tuple

from cue.scorer import FORBIDDEN, BreakCosts, BreakScorer
from cue.types import NO_SPACE_LANGS, Token, Transcript


def make_transcript(words: List[Tuple[str, int]], lang: str,
                    start: float = 0.5, cps: float = 12.0) -> Transcript:
    """Build a transcript from ``(text, word_id)`` tokens with even timing.

    ``cps`` sets how fast tokens are laid out in *displayed* characters per
    second (including the inter-word space for spaced languages, which is exactly
    how the CPS constraint counts them), so the requested ``cps`` matches the
    density the solver measures.
    """
    space = 0 if lang in NO_SPACE_LANGS else 1
    tokens: List[Token] = []
    t = start
    for text, wid in words:
        dur = max((len(text) + space) / cps, 1e-3)
        tokens.append(Token(text=text, start=t, end=t + dur, word_id=wid))
        t += dur
    return Transcript(tokens=tokens, lang=lang)


def japanese_words(pairs: List[Tuple[str, ...]]):
    """Expand a list of Japanese words into ``(char, word_id)`` char tokens.

    Each element of ``pairs`` is a word string; characters within a word share a
    word_id, so any break inside the word is detectable as mid-word.
    """
    out: List[Tuple[str, int]] = []
    for wid, word in enumerate(pairs):
        for ch in word:
            out.append((ch, wid))
    return out


class OracleScorer(BreakScorer):
    """A scorer that rewards breaking exactly at a given set of positions.

    Used to test the upper bound: with an oracle that strongly prefers the gold
    seams, the DP should reproduce the gold segmentation when it is admissible.
    """

    def __init__(self, gold_cue: set, gold_line: set, n: int):
        self.gold_cue = gold_cue
        self.gold_line = gold_line
        self.n = n

    def score(self, transcript: Transcript) -> BreakCosts:
        n = len(transcript.tokens)
        line = [50.0] * (n + 1)
        cue = [50.0] * (n + 1)
        for p in range(1, n):
            if transcript.is_mid_word(p):
                line[p] = cue[p] = FORBIDDEN
                continue
            if p in self.gold_line:
                line[p] = -100.0
            if p in self.gold_cue:
                cue[p] = -100.0
        line[0] = line[n] = cue[0] = cue[n] = 0.0
        return BreakCosts(line=line, cue=cue)
