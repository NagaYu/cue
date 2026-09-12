"""Borrowing time lowers reading-speed density where silence is available.

A fast, dense run of speech followed/surrounded by silence is over the CPS cap
if the cue is pinned to the spoken audio, but compliant once it borrows the
adjacent silence. This is something greedy/greedy-DP without borrowing cannot
achieve by re-splitting alone (splitting does not add time). [Compliant][SubER]
"""

from __future__ import annotations

from cue.dp import resegment
from cue.metrics.compliance import compliance_rates
from cue.profiles import NETFLIX
from tests.helpers import make_transcript


def _dense_transcript():
    # 34 single-character "words" (so splitting is unconstrained) spoken in ~1s,
    # with silence around them (transcript starts at 0.5s; a tail pad exists).
    words = [(chr(0x3042 + (i % 40)), i) for i in range(34)]  # distinct word_ids
    return make_transcript(words, lang="ja", cps=34.0, start=0.5)


def _peak_cps(sub):
    return max((seg.cps for seg in sub.segments), default=0.0)


def test_borrowing_enables_compliance():
    tr = _dense_transcript()
    cap = NETFLIX.cps_cap("ja")

    with_borrow = resegment(tr, NETFLIX, allow_borrow=True)
    without_borrow = resegment(tr, NETFLIX, allow_borrow=False)

    # With borrowing the whole thing is compliant.
    assert compliance_rates(with_borrow, NETFLIX)["cps_over"] == 0.0
    assert _peak_cps(with_borrow) <= cap + 1e-6

    # Without borrowing the dense run cannot meet the CPS cap by re-splitting.
    assert _peak_cps(without_borrow) > cap
    assert compliance_rates(without_borrow, NETFLIX)["cps_over"] > 0.0

    # And borrowing strictly reduces the peak density.
    assert _peak_cps(with_borrow) < _peak_cps(without_borrow)
