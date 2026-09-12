"""scripts/train.py -- train the BreakScorer head.

Fine-tunes a small multilingual encoder with a 2-logit-per-token head to predict,
for the gap after each token, P(line break) and P(cue break) as authored by
professionals. Labels come from :mod:`scripts.build_dataset` output. Trains only
on rows that kept their text (``redistributable`` / has ``surface``);
annotation-only rows are used at eval time by offset if surfaces are supplied
separately.

The encoder defaults to a compact multilingual model; distil/quantise at export
to hit the ~60M, CPU-friendly target ([Speed]). No ASR/translation anywhere --
inputs are tokens only ([Robust] across scripts, especially no-space).

Usage::

    python scripts/train.py --data data/cue_dataset.jsonl --out ./cue-scorer \
        --base microsoft/Multilingual-MiniLM-L12-H384 --epochs 3
    python scripts/train.py --data ... --out ./cue-scorer --push-to org/cue-scorer
"""

from __future__ import annotations

import argparse
import json
from typing import List


def main(argv=None) -> int:  # pragma: no cover - requires torch + a corpus
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModel, AutoTokenizer

    from cue.scorer import BreakHead

    ap = argparse.ArgumentParser(description="Train the Cue BreakScorer.")
    ap.add_argument("--data", required=True, help="JSONL from build_dataset.py")
    ap.add_argument("--out", default="./cue-scorer")
    ap.add_argument("--base", default="microsoft/Multilingual-MiniLM-L12-H384")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--push-to", default=None)
    args = ap.parse_args(argv)

    tok = AutoTokenizer.from_pretrained(args.base)

    rows = []
    with open(args.data, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("surface"):  # need words to train
                rows.append(r)
    if not rows:
        raise SystemExit("no redistributable rows with surfaces to train on")

    class BreakDS(Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            r = rows[i]
            words = r["surface"]
            enc = tok(words, is_split_into_words=True, truncation=True,
                      max_length=args.max_length)
            word_ids = enc.word_ids()
            line_lab = r["line_break"]
            cue_lab = r["cue_break"]
            y_line = [0.0] * len(enc["input_ids"])
            y_cue = [0.0] * len(enc["input_ids"])
            mask = [0.0] * len(enc["input_ids"])
            # Put the label on the *last* subword of each word (the gap token).
            last = {}
            for si, wid in enumerate(word_ids):
                if wid is not None:
                    last[wid] = si
            for wid, si in last.items():
                if wid < len(line_lab):
                    y_line[si] = float(line_lab[wid])
                    y_cue[si] = float(cue_lab[wid])
                    mask[si] = 1.0
            return {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "y_line": y_line, "y_cue": y_cue, "mask": mask,
            }

    def collate(batch):
        maxlen = max(len(b["input_ids"]) for b in batch)

        def pad(key, val=0):
            return torch.tensor([b[key] + [val] * (maxlen - len(b[key])) for b in batch])

        return {
            "input_ids": pad("input_ids", tok.pad_token_id or 0),
            "attention_mask": pad("attention_mask", 0),
            "y_line": pad("y_line", 0.0).float(),
            "y_cue": pad("y_cue", 0.0).float(),
            "mask": pad("mask", 0.0).float(),
        }

    dl = DataLoader(BreakDS(), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    encoder = AutoModel.from_pretrained(args.base)
    model = BreakHead(encoder)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model parameters: {n_params/1e6:.1f}M (target ~60M after export/distil)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    model.train()
    for ep in range(args.epochs):
        total = 0.0
        for batch in dl:
            opt.zero_grad()
            logits = model(batch["input_ids"], batch["attention_mask"])  # (B,T,2)
            m = batch["mask"].unsqueeze(-1)
            target = torch.stack([batch["y_line"], batch["y_cue"]], dim=-1)
            loss = (bce(logits, target) * m).sum() / m.sum().clamp(min=1)
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"epoch {ep+1}/{args.epochs}  loss={total/len(dl):.4f}")

    import os
    os.makedirs(args.out, exist_ok=True)
    encoder.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    torch.save(model.state_dict(), os.path.join(args.out, "break_head.pt"))
    print(f"saved encoder + head to {args.out}")

    if args.push_to:
        from huggingface_hub import HfApi
        HfApi().upload_folder(folder_path=args.out, repo_id=args.push_to, repo_type="model")
        print(f"pushed to https://huggingface.co/{args.push_to}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
