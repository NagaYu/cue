"""Cue: subtitle break-cost estimation and constraint-satisfying re-segmentation.

The package is organised around four cores (see the project README):

* ``cue.scorer``    -- BreakScorer, the small multilingual model that scores how
                       linguistically unnatural a break at each inter-token
                       position would be.
* ``cue.dp``        -- ConstraintSolver, a dynamic program that jointly chooses
                       cue boundaries and in-line breaks while *structurally*
                       guaranteeing the profile's hard constraints, and that
                       includes "borrowing time" (merge/re-split of adjacent
                       cues) in its search space.
* ``cue.profiles``  -- ProfileConfig, swappable normative profiles (Netflix-like,
                       BBC-like, custom).
* ``cue.baselines`` -- greedy character split and punctuation-priority rule
                       split, for comparison.

Supporting modules: ``cue.invert`` (reconstruct continuous transcript + gold
breaks from professional SRT/VTT), ``cue.metrics`` (SubER + normative compliance
+ linguistic break quality), and ``cue.cli``.

Design claims each function is meant to substantiate are recorded in its
docstring, tagged as one of:
    [SubER]     -- helps beat prior work on SubER
    [Compliant] -- structurally satisfies hard normative constraints
    [Robust]    -- robustness across languages, esp. no-space languages
    [Speed]     -- CPU throughput
"""

from cue.types import Line, Segment, Subtitle, Token, Transcript

__all__ = ["Token", "Transcript", "Line", "Segment", "Subtitle"]
__version__ = "0.1.0"
