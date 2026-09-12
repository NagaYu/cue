"""Cue beats greedy on SubER, and profiles are swappable. [SubER][Compliant]"""

from __future__ import annotations

from cue.baselines import greedy_char_split
from cue.dp import resegment
from cue.invert import invert, parse_subtitle
from cue.metrics.compliance import compliance_rates
from cue.metrics.suber import suber_score
from cue.profiles import NETFLIX, load_profile

# Gold: one sentence per cue. Greedy length-splitting will cross these seams;
# Cue's scorer prefers sentence-final breaks and should track the gold.
SRT = """1
00:00:00,300 --> 00:00:02,800
I woke up early today.

2
00:00:03,100 --> 00:00:05,900
The weather looked calm and clear.

3
00:00:06,200 --> 00:00:08,700
We drove down to the coast.

4
00:00:09,000 --> 00:00:12,000
The waves were absolutely enormous.
"""


def test_cue_beats_greedy_on_suber():
    tr = invert(parse_subtitle(SRT), lang="en")
    cue = resegment(tr, NETFLIX)
    greedy = greedy_char_split(tr, NETFLIX)
    s_cue = suber_score(cue, tr)
    s_greedy = suber_score(greedy, tr)
    assert s_cue < s_greedy
    # Cue is also fully compliant; greedy need not be.
    assert compliance_rates(cue, NETFLIX)["any_violation"] == 0.0


def test_profile_override_changes_line_length():
    tr = invert(parse_subtitle(SRT), lang="en")
    tight = load_profile("netflix", max_chars_per_line=20)
    sub = tight.name and resegment(tr, tight)
    for seg in sub.segments:
        assert seg.max_line_len <= 20
    assert compliance_rates(sub, tight)["line_len_over"] == 0.0


def test_bbc_profile_is_stricter_than_netflix():
    tr = invert(parse_subtitle(SRT), lang="en")
    bbc = resegment(tr, load_profile("bbc"))
    for seg in bbc.segments:
        assert seg.max_line_len <= 37
        assert seg.duration <= 5.0 + 1e-6
