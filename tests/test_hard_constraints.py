"""Every DP solution must satisfy the profile's hard constraints. [Compliant]"""

from __future__ import annotations

import random

import pytest

from cue.dp import resegment
from cue.metrics.compliance import compliance_rates
from cue.profiles import BBC, NETFLIX
from tests.helpers import make_transcript

WORDS_EN = ("the quick brown fox jumps over a very lazy sleepy dog while the "
            "morning sun slowly rises above distant quiet green rolling hills "
            "and birds begin to sing their bright cheerful songs again today").split()


def _en_transcript(n_words, cps, lang="en"):
    words = [(w, i) for i, w in enumerate((WORDS_EN * 5)[:n_words])]
    return make_transcript(words, lang=lang, cps=cps)


# CPS values are kept below the strictest cap (BBC = 15) with margin: the hard
# guarantee is that Cue emits no violating cue *when a feasible segmentation
# exists*, and gapless speech faster than the reading cap simply has none.
@pytest.mark.parametrize("profile", [NETFLIX, BBC])
@pytest.mark.parametrize("cps", [6.0, 10.0, 13.0])
@pytest.mark.parametrize("n_words", [12, 40, 90])
def test_dp_satisfies_hard_constraints(profile, cps, n_words):
    tr = _en_transcript(n_words, cps)
    sub = resegment(tr, profile)
    rates = compliance_rates(sub, profile)
    # Structural guarantee: no cue violates any hard constraint.
    assert rates["cps_over"] == 0.0
    assert rates["line_len_over"] == 0.0
    assert rates["line_count_over"] == 0.0
    assert rates["duration_over"] == 0.0
    assert rates["duration_under"] == 0.0
    assert rates["any_violation"] == 0.0


def test_dp_constraints_under_random_fuzz():
    rng = random.Random(0)
    for _ in range(40):
        n = rng.randint(5, 120)
        cps = rng.uniform(5.0, 13.0)
        profile = rng.choice([NETFLIX, BBC])
        tr = _en_transcript(n, cps)
        sub = resegment(tr, profile)
        rates = compliance_rates(sub, profile)
        assert rates["any_violation"] == 0.0, (n, cps, profile.name)


def test_output_covers_all_tokens_in_order():
    tr = _en_transcript(50, 10.0)
    sub = resegment(tr, NETFLIX)
    covered = []
    for seg in sub.segments:
        assert seg.start_tok < seg.end_tok
        for line in seg.lines:
            covered.extend(range(line.start, line.end))
    assert covered == list(range(len(tr.tokens)))
