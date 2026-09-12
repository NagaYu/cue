"""scripts/build_dataset.py -- build and (optionally) push the Cue dataset.

For every clip in a manifest it inverts the professional subtitle into a
continuous transcript and records the gold break positions -- the (input, gold)
pair the model learns from ([SubER]). Licence handling is first-class:

* ``redistributable: true``  -> the example keeps the transcript text.
* ``redistributable: false`` -> the example keeps **only the annotations**
  (per-token timing + break positions); ``text`` and per-token ``surface`` are
  dropped so nothing re-distributable leaks. The dataset card records this.

We never run ASR or translation; input is transcript + timing only.

Usage::

    python scripts/build_dataset.py --manifest data/sample/manifest.jsonl \
        --out data/cue_dataset.jsonl
    python scripts/build_dataset.py --manifest ... --push-to org/cue-breaks
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

from cue.invert import invert_file


def build_example(clip: Dict) -> Dict:
    """One dataset row from a manifest clip. Honours the redistribution flag."""
    lang = clip["lang"]
    tr = invert_file(clip["path"], lang=lang, source_norm=clip.get("norm"))
    redist = bool(clip.get("redistributable", True))

    tokens = tr.tokens
    n = len(tokens)
    example = {
        "id": clip.get("id", os.path.splitext(os.path.basename(clip["path"]))[0]),
        "lang": lang,
        "norm": clip.get("norm"),
        "license": clip.get("license"),
        "source": clip.get("source"),
        "redistributable": redist,
        "n_tokens": n,
        "word_id": [t.word_id for t in tokens],
        "start": [round(t.start, 3) for t in tokens],
        "end": [round(t.end, 3) for t in tokens],
        # Gold labels: 1 if a break of that kind follows this token.
        "line_break": [int(t.gold_line_break) for t in tokens],
        "cue_break": [int(t.gold_cue_break) for t in tokens],
    }
    if redist:
        example["text"] = tr.text_of(0, n)
        example["surface"] = [t.text for t in tokens]
    else:
        # Annotation-only: keep token lengths so timing/labels remain usable, but
        # not the words themselves.
        example["surface_len"] = [len(t.text) for t in tokens]
    return example


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the Cue break dataset.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="data/cue_dataset.jsonl")
    ap.add_argument("--push-to", default=None, help="HF dataset repo id to push to")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args(argv)

    with open(args.manifest, encoding="utf-8") as fh:
        clips = [json.loads(l) for l in fh if l.strip()]

    rows: List[Dict] = [build_example(c) for c in clips]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_annot_only = sum(1 for r in rows if not r["redistributable"])
    print(f"wrote {len(rows)} examples to {args.out} "
          f"({n_annot_only} annotation-only for licence reasons)")

    if args.push_to:
        _push(rows, args.push_to, args.private)
    return 0


def _push(rows, repo_id, private):  # pragma: no cover - network + heavy deps
    from datasets import Dataset  # type: ignore

    ds = Dataset.from_list(rows)
    ds.push_to_hub(repo_id, private=private)
    print(f"pushed {len(rows)} examples to https://huggingface.co/datasets/{repo_id}")
    print("Remember to complete the dataset card: per-split licences and which "
          "splits are annotation-only.")


if __name__ == "__main__":
    raise SystemExit(main())
