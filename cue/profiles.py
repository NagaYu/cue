"""ProfileConfig: swappable normative profiles.

A profile separates **hard constraints** (line length, line count, CPS, display
duration) -- which the DP removes from its search space so they are satisfied by
construction -- from **soft weights** used in the objective (how much to prefer a
balanced two-line split, comfortable reading speed, etc.).

The point of this module is that Cue never imposes a single "correct" norm:
organisations differ. Netflix-like and BBC-like profiles ship as presets, and
:meth:`ProfileConfig.override` / :func:`load_profile` let a team layer their own
rules on top. (Design claim: [Compliant] plus "no single ground truth".)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Optional


@dataclass(frozen=True)
class ProfileConfig:
    """A normative profile.

    Hard constraints (enforced structurally by the DP):
        max_chars_per_line : maximum characters in a single rendered line.
        max_lines          : maximum lines per cue (1 or 2 in practice).
        max_cps            : maximum characters-per-second (reading speed cap).
        min_duration       : minimum on-screen seconds for any cue.
        max_duration       : maximum on-screen seconds for any cue.
        min_gap            : minimum silent gap (s) enforced between cues; the
                             leftover slack is what "borrowing time" may claim.

    Soft weights (used only in the objective, never to prune):
        w_break            : weight on the model's break-cost at cue/line breaks.
        w_cps              : penalty per (CPS / max_cps) once above ``cps_comfort``.
        cps_comfort        : CPS below which reading speed is "comfortable".
        w_balance          : penalty for unequal two-line splits.
        w_short            : penalty for very short cues (encourages merging).
        w_lines            : penalty per extra line (prefer one line when it fits).
        target_fill        : preferred line fill ratio (of max_chars_per_line).
        w_fill             : penalty for deviating from ``target_fill``.
        w_cross_sentence   : penalty per sentence-final seam a cue swallows
                             (running past a "." into the next sentence). This is
                             what stops the DP crossing sentence boundaries just
                             to fill a line, and is decisive for SubER.
        w_cross_line_sentence : same idea, milder, for a *line* break placed so a
                             sentence end sits mid-line rather than at the wrap.
    """

    name: str

    # --- hard constraints ---
    max_chars_per_line: int = 42
    max_lines: int = 2
    max_cps: float = 20.0
    min_duration: float = 1.0
    max_duration: float = 7.0
    min_gap: float = 0.08
    # No-space languages measure reading speed in characters; the CPS cap is
    # typically lower. If set, it replaces max_cps for languages in
    # cue.types.NO_SPACE_LANGS.
    max_cps_no_space: Optional[float] = None

    # --- soft weights ---
    w_break: float = 1.0
    w_cps: float = 4.0
    cps_comfort: float = 0.85  # fraction of max_cps considered comfortable
    w_balance: float = 0.15
    w_short: float = 0.25
    w_lines: float = 0.05
    target_fill: float = 0.78
    w_fill: float = 0.1
    w_cross_sentence: float = 3.0
    w_cross_line_sentence: float = 1.0

    def cps_cap(self, lang: str) -> float:
        """Effective CPS cap for a language (honours ``max_cps_no_space``)."""
        from cue.types import NO_SPACE_LANGS

        if self.max_cps_no_space is not None and lang in NO_SPACE_LANGS:
            return self.max_cps_no_space
        return self.max_cps

    def override(self, **kwargs) -> "ProfileConfig":
        """Return a copy with fields overridden (organisation-specific rules).

        [Compliant] Lets a team tighten/loosen any hard or soft parameter without
        editing presets, so Cue does not push one house style on everyone.
        """
        return replace(self, **kwargs)

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d: dict) -> "ProfileConfig":
        fields = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in fields})


# ---------------------------------------------------------------------------
# Presets.
# ---------------------------------------------------------------------------

# Netflix-like: 42 chars/line, up to 2 lines, 20 CPS (17 for CJK), 1--7 s.
NETFLIX = ProfileConfig(
    name="netflix",
    max_chars_per_line=42,
    max_lines=2,
    max_cps=20.0,
    max_cps_no_space=17.0,
    min_duration=1.0 - 5.0 / 6.0 + 5.0 / 6.0,  # 5/6 s min in TTS spec ~= 0.833; keep 1.0 conservative
    max_duration=7.0,
)
# Netflix's timed-text style guide specifies a 5/6 s minimum; expose it exactly.
NETFLIX = NETFLIX.override(min_duration=5.0 / 6.0)

# BBC-like: shorter lines (~37), ~15 CPS target, 2--5 s.
BBC = ProfileConfig(
    name="bbc",
    max_chars_per_line=37,
    max_lines=2,
    max_cps=15.0,
    min_duration=2.0,
    max_duration=5.0,
    cps_comfort=0.85,
)

_PRESETS = {"netflix": NETFLIX, "bbc": BBC}


def load_profile(name_or_path: str, **overrides) -> ProfileConfig:
    """Resolve a profile by preset name or JSON file, then apply ``overrides``.

    Accepts ``"netflix"``, ``"bbc"``, or a path to a JSON file whose keys match
    :class:`ProfileConfig` fields. This is the single entry point the CLI, app
    and benchmarks use so custom org profiles drop in uniformly.
    """
    key = name_or_path.strip().lower()
    if key in _PRESETS:
        prof = _PRESETS[key]
    else:
        with open(name_or_path, "r", encoding="utf-8") as fh:
            prof = ProfileConfig.from_dict(json.load(fh))
    if overrides:
        prof = prof.override(**overrides)
    return prof


def available_profiles() -> list:
    return sorted(_PRESETS)
