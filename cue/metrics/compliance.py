"""Normative compliance rates.

Fraction of cues that violate each hard constraint of a profile. Cue's DP is
expected to score **0 on every rate by construction**; baselines are not, and the
gap is the point. Design claim: [Compliant].
"""

from __future__ import annotations

from typing import Dict

from cue.profiles import ProfileConfig
from cue.types import Subtitle


def compliance_rates(sub: Subtitle, profile: ProfileConfig, eps: float = 1e-6) -> Dict[str, float]:
    """Per-cue violation rates for one subtitle.

    Keys: ``cps_over``, ``line_len_over``, ``line_count_over``,
    ``duration_over``, ``duration_under``, ``any_violation``. Each is the
    fraction of cues violating that constraint (0..1). [Compliant] For Cue these
    should all be 0.
    """
    n = len(sub.segments)
    if n == 0:
        return {k: 0.0 for k in (
            "cps_over", "line_len_over", "line_count_over",
            "duration_over", "duration_under", "any_violation")}

    cap = profile.cps_cap(sub.lang)
    cps_over = line_len = line_cnt = dur_over = dur_under = any_v = 0
    for seg in sub.segments:
        v = False
        if seg.cps > cap + eps:
            cps_over += 1
            v = True
        if seg.max_line_len > profile.max_chars_per_line:
            line_len += 1
            v = True
        if seg.n_lines > profile.max_lines:
            line_cnt += 1
            v = True
        if seg.duration > profile.max_duration + eps:
            dur_over += 1
            v = True
        if seg.duration + eps < profile.min_duration:
            dur_under += 1
            v = True
        if v:
            any_v += 1

    return {
        "cps_over": cps_over / n,
        "line_len_over": line_len / n,
        "line_count_over": line_cnt / n,
        "duration_over": dur_over / n,
        "duration_under": dur_under / n,
        "any_violation": any_v / n,
    }


def aggregate_compliance(rates_list) -> Dict[str, float]:
    """Mean of several per-subtitle rate dicts (macro average over documents)."""
    if not rates_list:
        return {}
    keys = rates_list[0].keys()
    return {k: sum(r[k] for r in rates_list) / len(rates_list) for k in keys}
