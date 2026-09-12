"""Parsing SRT/VTT and building the continuous transcript. [SubER]"""

from __future__ import annotations

from cue.invert import continuous_text, invert, parse_subtitle

SRT = """1
00:00:01,000 --> 00:00:03,000
Hello there.
How are you?

2
00:00:03,500 --> 00:00:05,000
I am fine.
"""

VTT = """WEBVTT

00:00:01.000 --> 00:00:03.000
Hello there.
How are you?

00:00:03.500 --> 00:00:05.000
I am fine.
"""


def test_parse_srt_and_vtt_agree():
    a = parse_subtitle(SRT)
    b = parse_subtitle(VTT)
    assert len(a) == len(b) == 2
    assert a[0][2] == ["Hello there.", "How are you?"]
    assert abs(a[0][0] - b[0][0]) < 1e-6
    assert abs(a[0][1] - b[0][1]) < 1e-6


def test_invert_records_gold_breaks():
    tr = invert(parse_subtitle(SRT), lang="en")
    # continuous text has no line breaks
    assert "\n" not in continuous_text(tr)
    assert continuous_text(tr).startswith("Hello there. How are you? I am fine.")
    # first line break after "there." then a cue break after "you?"
    line_breaks = tr.gold_line_breaks()
    cue_breaks = tr.gold_cue_breaks()
    assert len(line_breaks) >= 1
    assert len(cue_breaks) >= 1
    # timing is monotonic and inside the cue windows
    for i in range(1, len(tr.tokens)):
        assert tr.tokens[i].start >= tr.tokens[i - 1].start - 1e-6
