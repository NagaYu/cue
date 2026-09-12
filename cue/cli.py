"""cli.py -- the ``cue`` command.

Usage::

    cue resegment input.srt --profile netflix --lang ja
    cue resegment input.vtt --profile bbc --lang en --out out.vtt --format vtt
    cue resegment in.srt --profile my_org.json --lang de --model ./cue-scorer
    cue baseline greedy input.srt --profile netflix --lang ja
    cue profiles

``resegment`` is the headline command: invert the file to a continuous
transcript, score it, run the constraint-satisfying DP, and print/write the
result. It also reports compliance so [Compliant] is visible from the terminal.
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from cue.baselines import run_baseline
from cue.dp import resegment
from cue.invert import invert_file
from cue.metrics.compliance import compliance_rates
from cue.profiles import available_profiles, load_profile
from cue.scorer import load_scorer
from cue.types import to_srt, to_vtt


def _serialize(sub, fmt: str) -> str:
    return to_vtt(sub) if fmt == "vtt" else to_srt(sub)


def _default_format(path: str) -> str:
    return "vtt" if path.lower().endswith(".vtt") else "srt"


def cmd_resegment(args) -> int:
    profile = load_profile(args.profile)
    tr = invert_file(args.input, lang=args.lang)
    scorer = load_scorer(model_path=args.model, onnx_path=args.onnx)
    sub = resegment(tr, profile, scorer=scorer, allow_borrow=not args.no_borrow)

    fmt = args.format or _default_format(args.out or args.input)
    text = _serialize(sub, fmt)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {len(sub)} cues to {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(text)

    rates = compliance_rates(sub, profile)
    print(
        "compliance (should be 0 for Cue): "
        + ", ".join(f"{k}={v:.3f}" for k, v in rates.items()),
        file=sys.stderr,
    )
    return 0


def cmd_baseline(args) -> int:
    profile = load_profile(args.profile)
    tr = invert_file(args.input, lang=args.lang)
    sub = run_baseline(args.method, tr, profile)
    fmt = args.format or _default_format(args.out or args.input)
    text = _serialize(sub, fmt)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {len(sub)} cues to {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    rates = compliance_rates(sub, profile)
    print("compliance: " + ", ".join(f"{k}={v:.3f}" for k, v in rates.items()), file=sys.stderr)
    return 0


def cmd_profiles(args) -> int:
    print("built-in profiles:", ", ".join(available_profiles()))
    print("(or pass a path to a JSON file matching cue.profiles.ProfileConfig fields)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cue", description="Cue: constraint-satisfying subtitle re-segmentation.")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("resegment", help="re-segment an SRT/VTT with the Cue model + DP")
    r.add_argument("input")
    r.add_argument("--profile", default="netflix", help="preset name or JSON path")
    r.add_argument("--lang", required=True, help="ISO code, e.g. ja zh th de en")
    r.add_argument("--out", default=None, help="output path (default: stdout)")
    r.add_argument("--format", choices=["srt", "vtt"], default=None)
    r.add_argument("--model", default=None, help="path/id of the BreakScorer model")
    r.add_argument("--onnx", default=None, help="path to an exported ONNX scorer")
    r.add_argument("--no-borrow", action="store_true", help="disable borrowing time")
    r.set_defaults(func=cmd_resegment)

    b = sub.add_parser("baseline", help="run a baseline splitter for comparison")
    b.add_argument("method", choices=["greedy", "punct"])
    b.add_argument("input")
    b.add_argument("--profile", default="netflix")
    b.add_argument("--lang", required=True)
    b.add_argument("--out", default=None)
    b.add_argument("--format", choices=["srt", "vtt"], default=None)
    b.set_defaults(func=cmd_baseline)

    pr = sub.add_parser("profiles", help="list available normative profiles")
    pr.set_defaults(func=cmd_profiles)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
