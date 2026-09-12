"""scorer.py -- BreakScorer, the core model.

BreakScorer answers one question at every inter-token position: *how unnatural
would a break here be?* It returns two costs per position -- one for a within-cue
line break and one for a cue boundary -- because the two decisions have different
linguistics (a cue boundary wants a stronger syntactic seam than a line wrap).

Two implementations share one interface:

* :class:`NeuralBreakScorer` -- a ~60M-parameter multilingual encoder
  (XLM-R-small-ish) with a two-logit-per-token head, run via PyTorch or an
  exported ONNX graph. This is the artifact published to the Hub.
* :class:`HeuristicBreakScorer` -- a dependency-free linguistic scorer. It is the
  fallback when no checkpoint is present, the cold-start teacher for weak
  supervision, and what the test-suite / CLI use out of the box.

Both must be *good on no-space languages*: for Japanese/Chinese/Thai the seam
between clauses is not marked by spaces, so scoring the phrase (bunsetsu)
boundary is the whole game. Design claims: [Robust], [SubER], [Speed].
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Sequence

from cue.types import NO_SPACE_LANGS, Transcript

# A break we must never make (inside a word). Kept finite so the DP arithmetic
# stays well-defined but large enough to dominate any realistic objective.
FORBIDDEN = 1e6


@dataclass
class BreakCosts:
    """Per-position break costs for one transcript.

    ``line[p]`` / ``cue[p]`` are the cost of placing a line break / cue boundary
    *before* token ``p`` (so ``p`` ranges over ``0..n`` inclusive; the ends are
    trivially free cue boundaries). Lower == more natural.
    """

    line: List[float]
    cue: List[float]

    def __len__(self) -> int:
        return len(self.line)


class BreakScorer:
    """Interface. Subclasses implement :meth:`score`."""

    def score(self, transcript: Transcript) -> BreakCosts:  # pragma: no cover - interface
        raise NotImplementedError

    def benchmark_cpu(self, transcript: Transcript, repeats: int = 20) -> float:
        """[Speed] Return median seconds to score ``transcript`` on CPU."""
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            self.score(transcript)
            times.append(time.perf_counter() - t0)
        times.sort()
        return times[len(times) // 2]


# ---------------------------------------------------------------------------
# Heuristic scorer.
# ---------------------------------------------------------------------------

SENTENCE_END = set("。．.!?！？…‥")
CLAUSE_MARK = set("、，,；;：:")
CLOSE_MARK = set("」』）)】〕》’”\"'")
OPEN_MARK = set("「『（(【〔《‘“")

# Japanese case/topic particles: a break *after* them is natural (they close a
# bunsetsu); a break *before* them is unnatural.
JA_PARTICLES = ["は", "が", "を", "に", "へ", "で", "と", "も", "や", "の", "から", "まで", "より", "ね", "よ", "な"]
JA_CONNECTIVES = ["そして", "しかし", "だが", "でも", "また", "つまり", "ただし", "および"]

# English (spaced) function words we should not strand at line end.
EN_FUNCTION = {
    "a", "an", "the", "of", "to", "in", "on", "at", "for", "and", "or", "but",
    "with", "by", "as", "is", "are", "was", "were", "be", "his", "her", "their",
    "my", "your", "our", "its", "this", "that", "these", "those", "not", "no",
}
EN_CONNECTIVES = {
    "and", "but", "or", "because", "so", "however", "then", "while", "when", "if",
    # relative/subordinating openers: breaking a line *before* them tracks the
    # clause boundary a professional would wrap at.
    "where", "which", "who", "whom", "whose", "that", "as", "since", "though",
    "although", "unless", "until", "before", "after", "whether",
}


class HeuristicBreakScorer(BreakScorer):
    """Language-aware rule scorer; the runnable default.

    [Robust] It handles no-space languages with particle/connective heuristics on
    the character stream, which is exactly where greedy character splitting
    fails. [Speed] It is O(n) and pure Python, so it also provides the CPU speed
    floor to compare the neural model against.
    """

    def score(self, transcript: Transcript) -> BreakCosts:
        toks = transcript.tokens
        n = len(toks)
        lang = transcript.lang
        line = [0.0] * (n + 1)
        cue = [0.0] * (n + 1)
        # Ends of the transcript are free, natural cue boundaries.
        line[0] = line[n] = 0.0
        cue[0] = cue[n] = 0.0

        no_space = lang in NO_SPACE_LANGS
        for p in range(1, n):
            if transcript.is_mid_word(p):
                line[p] = cue[p] = FORBIDDEN
                continue
            prev = toks[p - 1].text
            nxt = toks[p].text
            l, c = self._position_cost(prev, nxt, transcript, p, no_space)
            line[p] = l
            cue[p] = c
        return BreakCosts(line=line, cue=cue)

    def _position_cost(self, prev, nxt, transcript, p, no_space):
        """Cost of a line/cue break between ``prev`` and ``nxt``.

        Returns ``(line_cost, cue_cost)``, both in a roughly 0..3 range where 0
        is an ideal seam. The two differ because cue boundaries want a stronger
        syntactic break than a mere line wrap.
        """
        last = prev[-1] if prev else ""
        first = nxt[0] if nxt else ""

        # Strong seam: sentence-final punctuation just before the break.
        if last in SENTENCE_END:
            return 0.05, 0.0
        if last in CLOSE_MARK:
            return 0.2, 0.15
        if last in CLAUSE_MARK:
            return 0.35, 0.5
        # Don't break right before opening punctuation-attached content is fine,
        # but breaking so that opening punctuation ends a line is bad.
        if last in OPEN_MARK:
            return 2.5, 2.8
        if first in SENTENCE_END or first in CLAUSE_MARK or first in CLOSE_MARK:
            # would strand punctuation at the start of the next line
            return 2.8, 3.0

        if no_space:
            return self._no_space_cost(prev, nxt, transcript, p)
        return self._spaced_cost(prev, nxt)

    def _no_space_cost(self, prev, nxt, transcript, p):
        """[Robust] Bunsetsu-style scoring for no-space languages.

        Break is good just after a particle/connective boundary; bad in the
        middle of a nominal or right before a trailing particle.
        """
        lang = transcript.lang
        # Reconstruct a short window of surrounding text for multi-char cues.
        toks = transcript.tokens
        left = "".join(t.text for t in toks[max(0, p - 3):p])
        right = "".join(t.text for t in toks[p:p + 3])
        if lang == "ja":
            if any(left.endswith(part) for part in JA_PARTICLES):
                return 0.4, 0.55
            if any(right.startswith(cc) for cc in JA_CONNECTIVES):
                return 0.3, 0.35
            # Breaking right before a particle strands it -> unnatural.
            if any(right.startswith(part) for part in JA_PARTICLES):
                return 2.2, 2.4
        # Generic no-space fallback: a change of script (kana<->kanji, or
        # letter<->CJK) is a weak boundary signal; same-script is a poor seam.
        if _script(prev[-1]) != _script(nxt[0]):
            return 1.1, 1.3
        return 1.8, 2.0

    def _spaced_cost(self, prev, nxt):
        """Scoring for spaced languages (English-like)."""
        pw = prev.strip(".,;:!?\"'()[]").lower()
        nw = nxt.strip(".,;:!?\"'()[]").lower()
        # Don't strand a function word at the end of a line.
        if pw in EN_FUNCTION:
            return 2.0, 2.2
        # Breaking before a connective is natural (clause boundary).
        if nw in EN_CONNECTIVES:
            return 0.6, 0.5
        # Breaking before a capitalised token mid-cue may start a new clause.
        if nxt[:1].isupper():
            return 0.9, 0.8
        return 1.3, 1.5


def _script(ch: str) -> str:
    o = ord(ch)
    if 0x3040 <= o <= 0x309F:
        return "hira"
    if 0x30A0 <= o <= 0x30FF:
        return "kata"
    if 0x4E00 <= o <= 0x9FFF:
        return "han"
    if 0x0E00 <= o <= 0x0E7F:
        return "thai"
    if ch.isascii() and ch.isalpha():
        return "latin"
    return "other"


# ---------------------------------------------------------------------------
# Neural scorer (~60M) -- optional, requires torch/transformers.
# ---------------------------------------------------------------------------


class NeuralBreakScorer(BreakScorer):
    """~60M multilingual encoder with a 2-logit-per-token break head.

    The head predicts, for the gap *after* each subword, the log-odds that a
    professional would place (a) a line break and (b) a cue boundary there. Costs
    are ``-log P``, aligned back to Cue tokens by taking the first subword of each
    token. Runs via PyTorch, or via ONNX Runtime when ``onnx_path`` is given
    ([Speed] the exported graph is what we time on CPU).

    Falls back to :class:`HeuristicBreakScorer` for any position it cannot score
    (and mid-word positions are always forbidden), so the interface never returns
    something the DP can't consume.
    """

    def __init__(self, model_path: str, onnx_path: Optional[str] = None, device: str = "cpu"):
        self.model_path = model_path
        self.onnx_path = onnx_path
        self.device = device
        self._fallback = HeuristicBreakScorer()
        self._torch = None
        self._ort = None
        self._tok = None
        self._model = None
        self._load()

    def _load(self):
        from transformers import AutoTokenizer  # type: ignore

        self._tok = AutoTokenizer.from_pretrained(self.model_path)
        if self.onnx_path:
            import onnxruntime as ort  # type: ignore

            so = ort.SessionOptions()
            so.intra_op_num_threads = 0  # let ORT pick; timed in benchmarks
            self._ort = ort.InferenceSession(self.onnx_path, sess_options=so,
                                              providers=["CPUExecutionProvider"])
        else:
            import torch  # type: ignore
            from transformers import AutoModel  # type: ignore

            self._torch = torch
            base = AutoModel.from_pretrained(self.model_path)
            self._model = BreakHead(base).to(self.device).eval()
            # If a fine-tuned head checkpoint sits next to the encoder, load it.
            try:  # pragma: no cover - depends on artifacts
                state = torch.load(f"{self.model_path}/break_head.pt", map_location=self.device)
                self._model.load_state_dict(state, strict=False)
            except Exception:
                pass

    def score(self, transcript: Transcript) -> BreakCosts:
        try:
            probs = self._infer(transcript)  # per-token (p_line, p_cue) after token
        except Exception:
            return self._fallback.score(transcript)
        n = len(transcript.tokens)
        line = [0.0] * (n + 1)
        cue = [0.0] * (n + 1)
        import math

        for p in range(1, n):
            if transcript.is_mid_word(p):
                line[p] = cue[p] = FORBIDDEN
                continue
            pl, pc = probs[p - 1]
            pl = min(max(pl, 1e-4), 1 - 1e-4)
            pc = min(max(pc, 1e-4), 1 - 1e-4)
            # Cost that a *natural* break is present is -log P(break); the DP pays
            # this to break here, so high P(break) -> low cost.
            line[p] = -math.log(pl)
            cue[p] = -math.log(pc)
        return BreakCosts(line=line, cue=cue)

    def _infer(self, transcript: Transcript):
        # Build subword ids while remembering the first subword index of each
        # Cue token, so we can read off a per-token gap probability.
        words = [t.text for t in transcript.tokens]
        enc = self._tok(words, is_split_into_words=True, return_tensors="np",
                        truncation=True, max_length=512)
        word_ids = enc.word_ids(0) if hasattr(enc, "word_ids") else None
        if self.onnx_path:
            logits = self._ort.run(None, {k: v for k, v in enc.items()})[0][0]
        else:
            import numpy as np  # type: ignore

            with self._torch.no_grad():
                out = self._model(
                    self._torch.tensor(enc["input_ids"]),
                    self._torch.tensor(enc["attention_mask"]),
                )
            logits = out.cpu().numpy()[0]
        # logits: (seq, 2) -> sigmoid
        import numpy as np  # type: ignore

        p = 1.0 / (1.0 + np.exp(-logits))
        # map subword -> token: take the last subword of each word as the "gap"
        per_token = [(0.5, 0.5)] * len(words)
        if word_ids is not None:
            last_sub = {}
            for si, wid in enumerate(word_ids):
                if wid is not None:
                    last_sub[wid] = si
            for wid, si in last_sub.items():
                per_token[wid] = (float(p[si, 0]), float(p[si, 1]))
        return per_token


class BreakHead:  # thin wrapper; only instantiated when torch is present
    """Encoder + 2-way per-token break head. Defined lazily to avoid importing
    torch at module load. ~60M params when the encoder is an XLM-R-small."""

    def __new__(cls, base):  # pragma: no cover - requires torch
        import torch
        import torch.nn as nn

        class _Head(nn.Module):
            def __init__(self, encoder):
                super().__init__()
                self.encoder = encoder
                hidden = encoder.config.hidden_size
                self.drop = nn.Dropout(0.1)
                self.head = nn.Linear(hidden, 2)  # [line, cue]

            def forward(self, input_ids, attention_mask):
                h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                return self.head(self.drop(h))

        return _Head(base)


def load_scorer(model_path: Optional[str] = None, onnx_path: Optional[str] = None) -> BreakScorer:
    """Return the best available scorer.

    A neural scorer if ``model_path``/``onnx_path`` is given and its deps import;
    otherwise the heuristic scorer. The DP is agnostic to which it gets.
    """
    if model_path or onnx_path:
        try:
            return NeuralBreakScorer(model_path or onnx_path, onnx_path=onnx_path)
        except Exception:
            pass
    return HeuristicBreakScorer()
