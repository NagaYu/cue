"""Inversion is lossless and gold is recoverable (upper-bound of quality).

Two claims:
* Removing breaks and re-emitting them reproduces the source exactly (SubER 0).
* With an oracle scorer, the DP recovers the gold segmentation when it is
  admissible under the profile -- i.e. Cue's ceiling is the professional itself.
[SubER]
"""

from __future__ import annotations

from cue.dp import ConstraintSolver
from cue.invert import invert, parse_subtitle
from cue.metrics.suber import suber_score
from cue.profiles import NETFLIX
from cue.types import Line, Segment, Subtitle
from tests.helpers import OracleScorer

SRT = """1
00:00:00,500 --> 00:00:03,000
The meeting starts at nine sharp.

2
00:00:03,300 --> 00:00:06,000
Please bring your reports today.

3
00:00:06,400 --> 00:00:09,000
We will review last quarter first.
"""


def _gold_subtitle(tr):
    """Build the subtitle implied by the gold breaks (one line per cue here)."""
    segments = []
    start = 0
    n = len(tr.tokens)
    for i in range(n):
        if tr.tokens[i].gold_cue_break or i == n - 1:
            end = i + 1
            seg = Segment(
                lines=[Line(text=tr.text_of(start, end), start=start, end=end)],
                start_tok=start, end_tok=end,
                display_start=tr.tokens[start].start, display_end=tr.tokens[end - 1].end,
            )
            segments.append(seg)
            start = end
    return Subtitle(segments=segments, lang=tr.lang, profile_name="gold")


def test_inversion_roundtrip_is_lossless():
    tr = invert(parse_subtitle(SRT), lang="en")
    gold = _gold_subtitle(tr)
    # The gold segmentation scored against its own reference is a perfect match.
    assert suber_score(gold, tr) == 0.0


def test_oracle_dp_recovers_gold():
    tr = invert(parse_subtitle(SRT), lang="en")
    n = len(tr.tokens)
    # Exclude the trivial cue boundary at the transcript end.
    gold_cue = {p for p in tr.gold_cue_breaks() if p < n}
    gold_line = set(tr.gold_line_breaks())
    scorer = OracleScorer(gold_cue, gold_line, len(tr.tokens))
    sub = ConstraintSolver(NETFLIX, scorer=scorer).solve(tr)
    # Upper bound: the model's ceiling is the professional segmentation.
    assert suber_score(sub, tr) == 0.0
    # And the recovered cue boundaries are exactly the gold ones.
    rec = {seg.end_tok for seg in sub.segments if seg.end_tok < len(tr.tokens)}
    assert rec == gold_cue
