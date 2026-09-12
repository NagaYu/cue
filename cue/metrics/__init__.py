"""Evaluation metrics for Cue.

Primary metric is **SubER** (:mod:`cue.metrics.suber`) -- an established subtitle
metric; we do not invent our own. Secondary reporting: normative compliance
rates (:mod:`cue.metrics.compliance`) and linguistic break quality
(:mod:`cue.metrics.linguistic`).
"""

from cue.metrics.compliance import compliance_rates
from cue.metrics.linguistic import linguistic_break_quality
from cue.metrics.suber import suber_score

__all__ = ["suber_score", "compliance_rates", "linguistic_break_quality"]
