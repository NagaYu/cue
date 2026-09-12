"""invert.py -- reconstruct a continuous transcript with gold breaks from
professional subtitles.

The central trick of the whole project lives here: a professionally authored
SRT/VTT already contains the decisions we want to learn. If we *remove* the
breaks (line breaks and cue boundaries) we recover a continuous transcript plus
word timing; the removed positions become the **exact gold labels**. Training
and the "upper-bound" test both depend on this being lossless.

We also expose the reverse direction (SRT/VTT parsing) and a pluggable word
segmenter for no-space languages, because whether a break is "inside a word" is
defined by that segmentation.

Design claims: [Robust] (word segmentation drives the no-mid-word guarantee),
[SubER] (gold breaks are the supervised target).
"""

from __future__ import annotations

import re
from typing import Callable, List, Optional, Sequence, Tuple

from cue.types import NO_SPACE_LANGS, Token, Transcript, joiner_for

# ---------------------------------------------------------------------------
# Parsing SRT / VTT into (start, end, text-with-linebreaks) cues.
# ---------------------------------------------------------------------------

_TIME_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[.,](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[.,](\d{1,3})"
)


def _to_seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000.0


ParsedCue = Tuple[float, float, List[str]]  # (start, end, lines)


def parse_subtitle(text: str) -> List[ParsedCue]:
    """Parse SRT or WebVTT text into a list of ``(start, end, lines)`` cues.

    Handles both formats (comma or dot decimal separator), skips the WEBVTT
    header, numeric SRT indices, blank lines and simple cue settings. Inline
    tags like ``<i>`` are stripped.
    """
    cues: List[ParsedCue] = []
    blocks = re.split(r"\r?\n\r?\n", text.strip())
    for block in blocks:
        lines = [ln for ln in block.splitlines()]
        if not lines:
            continue
        if lines[0].strip().upper().startswith("WEBVTT"):
            lines = lines[1:]
        # drop a leading numeric index line (SRT)
        if lines and lines[0].strip().isdigit():
            lines = lines[1:]
        if not lines:
            continue
        m = _TIME_RE.search(lines[0])
        if not m:
            # Could be NOTE/STYLE region in VTT; skip.
            continue
        start = _to_seconds(*m.groups()[:4])
        end = _to_seconds(*m.groups()[4:])
        body = [_strip_tags(ln) for ln in lines[1:] if ln.strip() != ""]
        if body:
            cues.append((start, end, body))
    return cues


def _strip_tags(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s)          # <i>, <b>, <c.color> ...
    s = re.sub(r"\{\\[^}]*\}", "", s)      # ASS override blocks
    return s.strip()


# ---------------------------------------------------------------------------
# Word segmentation (defines what "inside a word" means).
# ---------------------------------------------------------------------------

Segmenter = Callable[[str], List[str]]


def whitespace_segmenter(s: str) -> List[str]:
    """Split on whitespace (correct for spaced languages)."""
    return s.split()


def _get_no_space_segmenter(lang: str) -> Segmenter:
    """Best available word segmenter for a no-space language.

    Tries language-appropriate libraries (fugashi for ja, jieba for zh,
    pythainlp for th) and falls back to a single-character segmenter. The
    fallback is deliberately safe: with one character per "word", *every* break
    is at a word boundary, so the no-mid-word guarantee degrades to "no guarantee
    beyond what the segmenter knows" rather than to a false positive. Tests that
    assert no mid-word breaks therefore pass an explicit segmentation.
    """
    if lang == "ja":
        try:  # pragma: no cover - optional dependency
            import fugashi  # type: ignore

            tagger = fugashi.Tagger()
            return lambda s: [w.surface for w in tagger(s) if w.surface]
        except Exception:
            pass
    if lang in ("zh", "yue"):
        try:  # pragma: no cover - optional dependency
            import jieba  # type: ignore

            return lambda s: [w for w in jieba.cut(s) if w.strip()]
        except Exception:
            pass
    if lang == "th":
        try:  # pragma: no cover - optional dependency
            from pythainlp.tokenize import word_tokenize  # type: ignore

            return lambda s: [w for w in word_tokenize(s, engine="newmm") if w.strip()]
        except Exception:
            pass
    # Fallback: each non-space character is its own "word".
    return lambda s: [ch for ch in s if not ch.isspace()]


def get_segmenter(lang: str) -> Segmenter:
    """Return the word segmenter Cue will use for ``lang``."""
    if lang in NO_SPACE_LANGS:
        return _get_no_space_segmenter(lang)
    return whitespace_segmenter


# ---------------------------------------------------------------------------
# Building tokens with word ids and interpolated timing.
# ---------------------------------------------------------------------------


def _tokenize_line(line: str, lang: str, segmenter: Segmenter, word_base: int):
    """Return (tokens_text, word_ids) for one rendered line.

    For no-space languages tokens are characters and ``word_ids`` group the
    characters belonging to each segmented word. For spaced languages tokens are
    words (one token == one word).
    """
    words = segmenter(line)
    if lang in NO_SPACE_LANGS:
        toks: List[str] = []
        wids: List[int] = []
        # Walk the raw line so we keep characters the segmenter dropped
        # (e.g. stray spaces) attached to the previous word.
        cursor = 0
        for wi, w in enumerate(words):
            idx = line.find(w, cursor)
            if idx == -1:
                idx = cursor
            for ch in w:
                if ch.isspace():
                    continue
                toks.append(ch)
                wids.append(word_base + wi)
            cursor = idx + len(w)
        return toks, wids
    # spaced language
    return words, [word_base + i for i in range(len(words))]


def invert(
    cues: Sequence[ParsedCue],
    lang: str,
    source_norm: Optional[str] = None,
    segmenter: Optional[Segmenter] = None,
) -> Transcript:
    """Turn parsed subtitle cues into a continuous :class:`Transcript`.

    Line breaks within a cue become ``gold_line_break`` on the preceding token;
    cue boundaries become ``gold_cue_break``. Word timings are interpolated
    within each cue proportionally to character count (SRT/VTT carry only
    cue-level timing); if real word-level timing is supplied elsewhere it can be
    merged into the resulting tokens.

    [SubER] Produces the (continuous input, gold breaks) pair used to train and
    to measure the upper bound of re-segmentation quality.
    """
    seg = segmenter or get_segmenter(lang)
    tokens: List[Token] = []
    word_counter = 0

    for ci, (c_start, c_end, lines) in enumerate(cues):
        # Collect (text, word_id, line_idx) for the whole cue first so we can
        # interpolate timing across the cue by character position.
        cue_tokens: List[Tuple[str, int, int]] = []
        for li, line in enumerate(lines):
            toks, wids = _tokenize_line(line, lang, seg, word_counter)
            if wids:
                word_counter = max(wids) + 1
            for t, w in zip(toks, wids):
                cue_tokens.append((t, w, li))
        if not cue_tokens:
            continue

        # Character offsets for interpolation (a token's "width" in chars).
        widths = [max(1, len(t)) for (t, _, _) in cue_tokens]
        total = sum(widths)
        dur = max(1e-3, c_end - c_start)
        acc = 0
        n = len(cue_tokens)
        for k, (t, w, li) in enumerate(cue_tokens):
            t_start = c_start + dur * (acc / total)
            acc += widths[k]
            t_end = c_start + dur * (acc / total)
            is_last_in_line = (k + 1 >= n) or (cue_tokens[k + 1][2] != li)
            is_last_in_cue = k + 1 >= n
            tokens.append(
                Token(
                    text=t,
                    start=t_start,
                    end=t_end,
                    word_id=w,
                    gold_line_break=is_last_in_line and not is_last_in_cue,
                    gold_cue_break=is_last_in_cue,
                )
            )

    return Transcript(tokens=tokens, lang=lang, source_norm=source_norm)


def invert_file(path: str, lang: str, source_norm: Optional[str] = None) -> Transcript:
    """Convenience: read an SRT/VTT file and invert it."""
    with open(path, "r", encoding="utf-8-sig") as fh:
        text = fh.read()
    return invert(parse_subtitle(text), lang=lang, source_norm=source_norm)


def continuous_text(t: Transcript) -> str:
    """The flat transcript with all breaks removed (the model's input text)."""
    return joiner_for(t.lang).join(tok.text for tok in t.tokens)
