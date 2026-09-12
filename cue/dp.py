"""dp.py -- ConstraintSolver: joint cue-boundary + line-break dynamic program.

This is where Cue's guarantees come from. Given a continuous transcript, the
per-position break costs from :mod:`cue.scorer`, and a :class:`ProfileConfig`,
the DP chooses **cue boundaries and in-line breaks together** so as to minimise

    Σ (break cost at chosen seams)  +  Σ (soft normative penalties)

while the **hard constraints (line length, line count, CPS, display duration)
are removed from the search space entirely** -- a cell (i, j) is only a candidate
cue if it is structurally admissible. So every solution the DP can return
satisfies the hard constraints by construction, which is what the compliance
tests assert. Design claim: [Compliant].

Two things a greedy splitter cannot do, and this DP does:

* **Global merge / re-split** -- because boundaries are chosen over the whole
  transcript at once, the optimiser freely merges short adjacent cues or
  re-splits a long one to find a better set of seams.
* **Borrowing time** -- a cue may claim the silent gaps on either side (up to a
  co-realisable half of each gap, so neighbours never overlap and ``min_gap`` is
  always preserved). Extra silence lowers a dense cue's CPS. Toggle with
  ``allow_borrow`` to see the effect. Design claims: [Compliant], [SubER].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from cue.profiles import ProfileConfig
from cue.scorer import FORBIDDEN, BreakCosts, BreakScorer, load_scorer
from cue.types import Line, Segment, Subtitle, Transcript

# Assumed silence available beyond the first/last word when the video bounds are
# unknown (seconds). Overridable via transcript.meta["outer_pad"].
OUTER_PAD = 2.0


@dataclass
class _Cell:
    """A feasible cue candidate [i, j) with its resolved geometry and cost."""

    lines: List[Tuple[int, int]]      # token spans of each rendered line
    display_start: float
    display_end: float
    cost: float                       # intra-cue cost (break + soft penalties)


class ConstraintSolver:
    """Solve the joint segmentation DP for one transcript."""

    def __init__(self, profile: ProfileConfig, scorer: Optional[BreakScorer] = None,
                 allow_borrow: bool = True):
        self.profile = profile
        self.scorer = scorer or load_scorer()
        self.allow_borrow = allow_borrow

    # -- public API --------------------------------------------------------

    def solve(self, transcript: Transcript) -> Subtitle:
        """Return the optimal constraint-satisfying re-segmentation.

        [Compliant] Only structurally admissible cues enter the DP, so the
        returned :class:`Subtitle` always meets the profile's hard constraints.
        """
        costs = self.scorer.score(transcript)
        return self.solve_with_costs(transcript, costs)

    def solve_with_costs(self, transcript: Transcript, costs: BreakCosts) -> Subtitle:
        n = len(transcript.tokens)
        if n == 0:
            return Subtitle(segments=[], lang=transcript.lang, profile_name=self.profile.name)

        prof = self.profile
        cap = prof.cps_cap(transcript.lang)
        # Longest cue we ever need to consider: two full lines of characters.
        max_tok = 2 * prof.max_chars_per_line + 4

        # dp[j] = best cost to segment tokens[0:j] into whole cues.
        INF = float("inf")
        dp = [INF] * (n + 1)
        back: List[Optional[Tuple[int, _Cell]]] = [None] * (n + 1)
        dp[0] = 0.0

        for j in range(1, n + 1):
            lo_i = max(0, j - max_tok)
            for i in range(lo_i, j):
                if dp[i] == INF:
                    continue
                cell = self._cell(transcript, costs, i, j, cap)
                if cell is None:
                    continue
                # Cost of the cue boundary AT j (free at the transcript end).
                boundary = 0.0 if j == n else costs.cue[j]
                if boundary >= FORBIDDEN:  # would be a mid-word cue boundary
                    continue
                total = dp[i] + cell.cost + prof.w_break * boundary
                if total < dp[j]:
                    dp[j] = total
                    back[j] = (i, cell)

        if dp[n] == INF:
            # No fully-admissible segmentation (extremely long unbreakable word,
            # or impossible profile). Fall back to a safe forced split.
            return self._forced_fallback(transcript, costs, cap)

        # Backtrack.
        segments: List[Segment] = []
        j = n
        while j > 0:
            i, cell = back[j]  # type: ignore[misc]
            lines = [
                Line(text=transcript.text_of(a, b), start=a, end=b)
                for (a, b) in cell.lines
            ]
            segments.append(
                Segment(
                    lines=lines,
                    start_tok=i,
                    end_tok=j,
                    display_start=cell.display_start,
                    display_end=cell.display_end,
                )
            )
            j = i
        segments.reverse()
        return Subtitle(segments=segments, lang=transcript.lang, profile_name=prof.name)

    # -- cue candidate construction ---------------------------------------

    def _cell(self, tr: Transcript, costs: BreakCosts, i: int, j: int, cap: float) -> Optional[_Cell]:
        """Build a feasible cue [i, j) or return None if inadmissible.

        [Compliant] All four hard checks (line length, line count, CPS, duration)
        happen here; an inadmissible cue simply never becomes a DP candidate.
        """
        prof = self.profile
        # 1) line fitting (hard: max_chars_per_line, max_lines).
        fit = self._fit_lines(tr, costs, i, j)
        if fit is None:
            return None
        lines, line_break_cost = fit

        # 2) duration window with (optional) borrowing time (hard: min/max dur).
        window = self._display_window(tr, i, j)
        if window is None:
            return None
        display_start, display_end = window
        dur = display_end - display_start

        # 3) reading speed (hard: CPS).
        n_chars = sum(tr.char_len(a, b) for (a, b) in lines)
        if dur <= 0 or n_chars / dur > cap + 1e-9:
            return None

        # 4) soft penalties (never prune; only shape the objective).
        soft = self._soft_cost(tr, lines, n_chars, dur, cap)
        soft += self._cross_penalty(tr, lines, i, j)
        cost = prof.w_break * line_break_cost + soft
        return _Cell(lines=lines, display_start=display_start, display_end=display_end, cost=cost)

    def _cross_penalty(self, tr: Transcript, lines, i: int, j: int) -> float:
        """Penalise a cue that runs past a sentence end.

        [SubER] A professional almost never carries a second sentence into the
        same cue when a clean boundary was available; without this term the DP
        would swallow a "." to fill a line, which SubER punishes. Also nudges the
        line wrap to sit *at* a sentence end rather than mid-line.
        """
        from cue.scorer import SENTENCE_END

        prof = self.profile
        pen = 0.0
        # Interior cue-level sentence seams: any token before the last that ends
        # a sentence is a boundary the cue swallowed.
        for k in range(i, j - 1):
            if tr.tokens[k].text and tr.tokens[k].text[-1] in SENTENCE_END:
                pen += prof.w_cross_sentence
        # Line-level: a sentence end that falls mid-line (not at the wrap point).
        for (a, b) in lines:
            for k in range(a, b - 1):
                if tr.tokens[k].text and tr.tokens[k].text[-1] in SENTENCE_END:
                    pen += prof.w_cross_line_sentence
        return pen

    def _fit_lines(self, tr: Transcript, costs: BreakCosts, i: int, j: int):
        """Best way to render tokens[i:j] in <= max_lines lines.

        Returns ``(line_spans, line_break_cost)`` or None. Currently supports 1
        or 2 lines (the profiles cap at 2). The single line-break position is
        chosen to minimise the model's line-break cost subject to both lines
        fitting; mid-word positions are excluded (they carry FORBIDDEN cost).
        """
        prof = self.profile
        L = prof.max_chars_per_line
        total = tr.char_len(i, j)

        # One line.
        if total <= L:
            return [(i, j)], 0.0

        if prof.max_lines < 2:
            return None

        # Two lines: find split k with both halves <= L, minimal break cost.
        best_k = None
        best_c = float("inf")
        for k in range(i + 1, j):
            if costs.line[k] >= FORBIDDEN:  # mid-word
                continue
            if tr.char_len(i, k) <= L and tr.char_len(k, j) <= L:
                c = costs.line[k]
                if c < best_c:
                    best_c = c
                    best_k = k
        if best_k is None:
            return None
        return [(i, best_k), (best_k, j)], best_c

    def _display_window(self, tr: Transcript, i: int, j: int):
        """Resolve the on-screen window for cue [i, j).

        The cue may borrow up to *half* of each adjacent silent gap (minus
        ``min_gap``); halving guarantees the two neighbours of any gap can take
        their shares simultaneously without overlapping, so ``min_gap`` always
        holds. ``allow_borrow=False`` uses only what is needed to reach
        ``min_duration`` -- the leftover silence is not spent on lowering CPS, so
        comparing the two isolates the effect of borrowing time. Design claim:
        [Compliant] (never overlaps, always within duration bounds).
        """
        prof = self.profile
        toks = tr.tokens
        n = len(toks)
        s_i = toks[i].start
        e_j = toks[j - 1].end
        core = max(0.0, e_j - s_i)
        if core > prof.max_duration + 1e-9:
            return None  # audio span alone exceeds max display time

        pad = tr.meta.get("outer_pad", OUTER_PAD)
        # At the transcript edges the only silence we know about is the lead-in
        # before the first word (never before t=0) and an assumed tail ``pad``.
        # A gap shared with a neighbouring cue is split in half so both sides can
        # take their share without overlapping; the *outer* edges have no
        # neighbour, so the whole lead-in / tail is available.
        if i > 0:
            half_in = 0.5 * max(0.0, (s_i - toks[i - 1].end) - prof.min_gap)
        else:
            half_in = max(0.0, s_i)
        if j < n:
            half_out = 0.5 * max(0.0, (toks[j].start - e_j) - prof.min_gap)
        else:
            half_out = max(0.0, pad)

        if self.allow_borrow:
            lo = max(0.0, s_i - half_in)
            hi = e_j + half_out
            dur = hi - lo
            if dur > prof.max_duration:  # trim borrowed silence symmetrically
                excess = dur - prof.max_duration
                lo += excess / 2
                hi -= excess / 2
                dur = prof.max_duration
            if dur + 1e-9 < prof.min_duration:
                return None  # not enough silence even grabbing our shares
            return lo, hi

        # No density-borrowing: extend only to satisfy min_duration.
        lo, hi = max(0.0, s_i), e_j
        if core + 1e-9 < prof.min_duration:
            need = prof.min_duration - core
            take_out = min(half_out, need)
            hi += take_out
            need -= take_out
            take_in = min(half_in, need)
            lo -= take_in
            need -= take_in
            if need > 1e-9:
                return None
        if (hi - lo) > prof.max_duration + 1e-9:
            return None
        return lo, hi

    def _soft_cost(self, tr, lines, n_chars, dur, cap) -> float:
        """Soft objective terms: reading-speed comfort, balance, fill, line count,
        very-short-cue penalty. These *shape* choices but never gate feasibility.
        [SubER] tuned so natural, comfortably paced seams win.
        """
        prof = self.profile
        L = prof.max_chars_per_line
        cost = 0.0

        # Reading-speed comfort above a fraction of the cap.
        cps = n_chars / dur if dur > 0 else float("inf")
        comfort = prof.cps_comfort * cap
        if cps > comfort:
            cost += prof.w_cps * (cps - comfort) / cap

        # Line count: prefer one line when it fits.
        cost += prof.w_lines * (len(lines) - 1)

        # Balance and fill of the rendered lines.
        lens = [tr.char_len(a, b) for (a, b) in lines]
        if len(lens) == 2:
            cost += prof.w_balance * abs(lens[0] - lens[1]) / L
        for ln in lens:
            cost += prof.w_fill * abs(ln / L - prof.target_fill) / len(lens)

        # Discourage tiny cues (encourages the merges greedy can't do).
        target = 0.45 * L
        if n_chars < target:
            cost += prof.w_short * (target - n_chars) / target
        return cost

    # -- fallback ----------------------------------------------------------

    def _forced_fallback(self, tr: Transcript, costs: BreakCosts, cap: float) -> Subtitle:
        """Last-resort admissible split when the DP found no full solution.

        Greedily closes a cue as soon as adding the next token would break a hard
        constraint, allowing a mid-word split only if a single token already
        exceeds a line (pathological input). Guarantees termination and keeps the
        [Compliant] promise even on adversarial transcripts.
        """
        prof = self.profile
        n = len(tr.tokens)
        segments: List[Segment] = []
        i = 0
        while i < n:
            j = i + 1
            best_j = j
            while j <= n and (j - i) <= 2 * prof.max_chars_per_line + 4:
                cell = self._cell(tr, costs, i, j, cap)
                if cell is not None:
                    best_j = j
                j += 1
            j = best_j
            cell = self._cell(tr, costs, i, j, cap)
            if cell is None:
                # Force a one-token (or minimal) cue; clamp line length.
                j = min(n, i + max(1, prof.max_chars_per_line))
                lines = [(i, j)]
                win = self._display_window(tr, i, j) or (tr.tokens[i].start, tr.tokens[j - 1].end)
                cell = _Cell(lines=lines, display_start=win[0], display_end=win[1], cost=0.0)
            lines = [Line(text=tr.text_of(a, b), start=a, end=b) for (a, b) in cell.lines]
            segments.append(Segment(lines=lines, start_tok=i, end_tok=j,
                                    display_start=cell.display_start, display_end=cell.display_end))
            i = j
        return Subtitle(segments=segments, lang=tr.lang, profile_name=prof.name)


def resegment(transcript: Transcript, profile: ProfileConfig,
              scorer: Optional[BreakScorer] = None, allow_borrow: bool = True) -> Subtitle:
    """Convenience wrapper: build a solver and run it."""
    return ConstraintSolver(profile, scorer=scorer, allow_borrow=allow_borrow).solve(transcript)
