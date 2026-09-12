"""Core data types shared across Cue.

The central abstraction is the :class:`Transcript`: a flat sequence of
:class:`Token` objects carrying timing, plus knowledge of *word* membership so
that break positions inside a word can be detected exactly. Everything
downstream (scorer, DP, baselines, metrics) operates on this structure, which is
why it lives in its own dependency-free module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

# Languages written without inter-word spaces. For these, tokens are characters
# and "word" boundaries come from a segmenter (see cue.invert); breaking between
# two tokens with the same ``word_id`` is a mid-word break.
NO_SPACE_LANGS = {"ja", "zh", "th", "yue", "lo", "km", "my"}


def joiner_for(lang: str) -> str:
    """Return the string used to join tokens back into display text.

    [Robust] No-space languages join with "" (so character counts and rendered
    lines are correct); spaced languages join with a single space.
    """
    return "" if lang in NO_SPACE_LANGS else " "


@dataclass
class Token:
    """A single atomic unit of the transcript.

    For spaced languages one token is one whitespace-delimited word. For
    no-space languages one token is one character, and ``word_id`` groups the
    characters that a segmenter judged to be one word.

    Timing is in seconds. ``start``/``end`` may be interpolated when only
    cue-level timing was available in the source (see cue.invert).
    """

    text: str
    start: float
    end: float
    word_id: int  # tokens sharing a word_id belong to the same word
    # True if the source subtitle placed a break of this kind *after* this token.
    gold_line_break: bool = False
    gold_cue_break: bool = False

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class Transcript:
    """A continuous transcript: professional breaks removed, timing kept.

    ``tokens`` is the ordered list. ``lang`` selects join/segmentation behaviour.
    ``source_norm`` records which normative profile the *original* subtitles were
    authored under (used as a label during evaluation), when known.
    """

    tokens: List[Token]
    lang: str
    source_norm: Optional[str] = None
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.tokens)

    def text_of(self, i: int, j: int) -> str:
        """Rendered text of tokens[i:j] using the language's joiner."""
        return joiner_for(self.lang).join(t.text for t in self.tokens[i:j])

    def char_len(self, i: int, j: int) -> int:
        """Displayed character length of tokens[i:j] (incl. inter-word spaces)."""
        return len(self.text_of(i, j))

    def is_mid_word(self, pos: int) -> bool:
        """True if a break *before* token ``pos`` would fall inside a word.

        [Robust] For no-space languages this is the exact test the "never split a
        Japanese word" guarantee relies on.
        """
        if pos <= 0 or pos >= len(self.tokens):
            return False
        return self.tokens[pos - 1].word_id == self.tokens[pos].word_id

    def gold_cue_breaks(self) -> List[int]:
        """Token positions (before-index) where the source had a cue boundary."""
        return [i + 1 for i, t in enumerate(self.tokens) if t.gold_cue_break]

    def gold_line_breaks(self) -> List[int]:
        return [i + 1 for i, t in enumerate(self.tokens) if t.gold_line_break]


@dataclass
class Line:
    """One rendered line within a cue."""

    text: str
    start: int  # token index (inclusive)
    end: int    # token index (exclusive)

    @property
    def length(self) -> int:
        return len(self.text)


@dataclass
class Segment:
    """One cue (subtitle event): one or two lines with a display window."""

    lines: List[Line]
    start_tok: int
    end_tok: int
    display_start: float
    display_end: float

    @property
    def n_lines(self) -> int:
        return len(self.lines)

    @property
    def n_chars(self) -> int:
        return sum(l.length for l in self.lines)

    @property
    def duration(self) -> float:
        return max(0.0, self.display_end - self.display_start)

    @property
    def cps(self) -> float:
        d = self.duration
        return self.n_chars / d if d > 0 else float("inf")

    @property
    def max_line_len(self) -> int:
        return max((l.length for l in self.lines), default=0)


@dataclass
class Subtitle:
    """A full re-segmentation: an ordered list of cues plus provenance."""

    segments: List[Segment]
    lang: str
    profile_name: str = ""

    def __len__(self) -> int:
        return len(self.segments)


def render_srt_time(t: float) -> str:
    """Seconds -> ``HH:MM:SS,mmm`` (SRT timestamp)."""
    if t < 0:
        t = 0.0
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def render_vtt_time(t: float) -> str:
    """Seconds -> ``HH:MM:SS.mmm`` (WebVTT timestamp)."""
    return render_srt_time(t).replace(",", ".")


def to_srt(sub: Subtitle) -> str:
    """Serialise a :class:`Subtitle` to SRT text."""
    out: List[str] = []
    for idx, seg in enumerate(sub.segments, 1):
        out.append(str(idx))
        out.append(f"{render_srt_time(seg.display_start)} --> {render_srt_time(seg.display_end)}")
        out.extend(l.text for l in seg.lines)
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def to_vtt(sub: Subtitle) -> str:
    """Serialise a :class:`Subtitle` to WebVTT text."""
    out: List[str] = ["WEBVTT", ""]
    for seg in sub.segments:
        out.append(f"{render_vtt_time(seg.display_start)} --> {render_vtt_time(seg.display_end)}")
        out.extend(l.text for l in seg.lines)
        out.append("")
    return "\n".join(out).rstrip() + "\n"
