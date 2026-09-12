"""No break may fall inside a Japanese word. [Robust]

This is the headline no-space-language guarantee: with words that span multiple
characters, neither a line break nor a cue boundary may land inside a word.
Greedy character splitting (the common default) violates it; Cue must not.
"""

from __future__ import annotations

from cue.baselines import greedy_char_split
from cue.dp import resegment
from cue.metrics.linguistic import linguistic_break_quality
from cue.profiles import NETFLIX
from tests.helpers import japanese_words, make_transcript

# A short passage; multi-character words so mid-word breaks are possible.
JA = [
    "私", "は", "昨日", "友達", "と", "一緒", "に", "新しい", "映画", "を",
    "見", "に", "行き", "まし", "た", "とても", "面白かっ", "た", "です",
    "また", "来週", "見", "たい", "と", "思い", "ます",
]


def _ja_transcript(cps=8.0):
    words = japanese_words(JA)
    return make_transcript(words, lang="ja", cps=cps)


def test_cue_never_breaks_inside_a_word():
    tr = _ja_transcript()
    sub = resegment(tr, NETFLIX)
    ling = linguistic_break_quality(sub, tr)
    assert ling["mid_word_rate"] == 0.0
    # There should actually be some breaks (otherwise the test is vacuous).
    assert ling["n_breaks"] >= 1


def test_every_line_starts_and_ends_at_word_boundary():
    tr = _ja_transcript()
    sub = resegment(tr, NETFLIX)
    for seg in sub.segments:
        for line in seg.lines:
            if line.start > 0:
                assert not tr.is_mid_word(line.start)
            if line.end < len(tr.tokens):
                assert not tr.is_mid_word(line.end)


def test_greedy_baseline_does_break_midword_here():
    """Sanity: the failure mode is real -- greedy splits words on this material."""
    tr = _ja_transcript(cps=8.0)
    greedy = greedy_char_split(tr, NETFLIX)
    ling = linguistic_break_quality(greedy, tr)
    assert ling["mid_word_rate"] > 0.0
