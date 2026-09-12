"""scripts/export.py -- export the BreakScorer to ONNX / GGUF and time it on CPU.

Writes an ONNX graph of the encoder+head (dynamic seq length), optionally applies
dynamic int8 quantisation, and measures CPU latency per hour of video so the
[Speed] claim is backed by a number. GGUF export is provided for llama.cpp-style
CPU inference of the encoder when the optional converter is available; it is
best-effort and skipped with a clear message otherwise.

Usage::

    python scripts/export.py --model ./cue-scorer --out ./cue-scorer/onnx
    python scripts/export.py --model ./cue-scorer --out ./cue-scorer/onnx --quantize
"""

from __future__ import annotations

import argparse
import os
import time


def export_onnx(model_dir: str, out_dir: str, quantize: bool) -> str:  # pragma: no cover
    import torch
    from transformers import AutoModel, AutoTokenizer

    from cue.scorer import BreakHead

    os.makedirs(out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    encoder = AutoModel.from_pretrained(model_dir)
    model = BreakHead(encoder).eval()
    head_path = os.path.join(model_dir, "break_head.pt")
    if os.path.exists(head_path):
        model.load_state_dict(torch.load(head_path, map_location="cpu"), strict=False)

    dummy = tok("This is a test sentence for export.", return_tensors="pt")
    onnx_path = os.path.join(out_dir, "cue_scorer.onnx")
    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"]),
        onnx_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["break_logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "break_logits": {0: "batch", 1: "seq"},
        },
        opset_version=17,
    )
    tok.save_pretrained(out_dir)
    print(f"wrote {onnx_path}")

    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        q_path = os.path.join(out_dir, "cue_scorer.int8.onnx")
        quantize_dynamic(onnx_path, q_path, weight_type=QuantType.QInt8)
        print(f"wrote {q_path} (int8)")
        return q_path
    return onnx_path


def export_gguf(model_dir: str, out_dir: str):  # pragma: no cover
    """Best-effort GGUF export for CPU inference via llama.cpp-family runtimes."""
    try:
        import subprocess
        script = os.environ.get("LLAMA_CONVERT_HF", "convert_hf_to_gguf.py")
        out = os.path.join(out_dir, "cue_scorer.gguf")
        subprocess.run(["python", script, model_dir, "--outfile", out], check=True)
        print(f"wrote {out}")
    except Exception as e:
        print(f"GGUF export skipped ({e}). Set LLAMA_CONVERT_HF to the llama.cpp "
              "converter path to enable it.")


def benchmark_cpu(onnx_path: str, out_dir: str, seconds_of_video: float = 3600.0):  # pragma: no cover
    """Time the exported model on CPU and extrapolate to one hour of video.

    Uses the ONNX scorer path in cue.scorer against a representative transcript,
    reporting seconds to process an hour of speech ([Speed]).
    """
    from cue.scorer import NeuralBreakScorer
    from cue.invert import invert_file

    scorer = NeuralBreakScorer(out_dir, onnx_path=onnx_path)
    tr = invert_file("data/sample/en_netflix.srt", lang="en")
    clip_seconds = max(1e-6, tr.tokens[-1].end - tr.tokens[0].start)
    per_call = scorer.benchmark_cpu(tr, repeats=20)
    factor = seconds_of_video / clip_seconds
    print(f"scorer: {per_call*1000:.1f} ms for {clip_seconds:.1f}s of video")
    print(f"=> ~{per_call*factor:.1f} s of scoring per hour of video (CPU)")


def main(argv=None) -> int:  # pragma: no cover
    ap = argparse.ArgumentParser(description="Export + time the Cue scorer.")
    ap.add_argument("--model", required=True, help="trained model dir")
    ap.add_argument("--out", default=None, help="output dir (default: <model>/onnx)")
    ap.add_argument("--quantize", action="store_true")
    ap.add_argument("--gguf", action="store_true")
    ap.add_argument("--push-to", default=None)
    args = ap.parse_args(argv)

    out_dir = args.out or os.path.join(args.model, "onnx")
    onnx_path = export_onnx(args.model, out_dir, args.quantize)
    if args.gguf:
        export_gguf(args.model, out_dir)
    benchmark_cpu(onnx_path, out_dir)

    if args.push_to:
        from huggingface_hub import HfApi
        HfApi().upload_folder(folder_path=out_dir, repo_id=args.push_to, repo_type="model")
        print(f"pushed exports to https://huggingface.co/{args.push_to}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
