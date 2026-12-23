"""Measure exactness of generated rewrites, including held-out widths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .generate import generate_rows, load_model
from .rules import rollout, row_to_text, text_to_row


@torch.inference_mode()
def score_prompt(
    model: GPT, tokenizer: CharTokenizer, rule: int, initial_text: str, rows: int, device: torch.device
) -> dict:
    initial = text_to_row(initial_text)
    prompt = f"@{rule:03d}\n{initial_text}\n"
    generated_text = generate_rows(model, tokenizer, prompt, rows, rule=rule)
    expected = [row_to_text(row) for row in rollout(initial, rule, rows)]
    actual = generated_text.splitlines()
    cell_counts = []
    row_exact = []
    for expected_row, actual_row in zip(expected, actual):
        width = len(expected_row)
        matches = sum(a == b for a, b in zip(expected_row, actual_row))
        cell_counts.append((matches, width))
        row_exact.append(actual_row == expected_row)
    # Rollout exactness: once a row differs, later rows may as well, so this is
    # stricter than per-row accuracy.
    rollout_exact = len(actual) == rows and all(row_exact)
    return {
        "rule": rule,
        "width": len(initial),
        "rows": rows,
        "cell_matches": sum(x for x, _ in cell_counts),
        "cell_total": sum(y for _, y in cell_counts),
        "row_exact": sum(row_exact),
        "rollout_exact": rollout_exact,
        "expected": expected,
        "actual": actual,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="artifacts/glyph_gpt.pt")
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--rule", type=int, default=110)
    parser.add_argument("--widths", type=int, nargs="+", default=[16, 24, 28, 32])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="artifacts/evaluation.json")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    model, tokenizer, metadata = load_model(args.checkpoint, device)
    rng = np.random.default_rng(args.seed)
    results = []
    for width in args.widths:
        entries = []
        for _ in range(args.samples):
            initial = "".join("#" if bit else "." for bit in rng.integers(0, 2, width))
            entries.append(score_prompt(model, tokenizer, args.rule, initial, args.rows, device))
        summary = {
            "rule": args.rule,
            "width": width,
            "samples": len(entries),
            "rows": args.rows,
            "cell_accuracy": sum(e["cell_matches"] for e in entries)
            / sum(e["cell_total"] for e in entries),
            "row_exact_rate": sum(e["row_exact"] for e in entries)
            / sum(e["rows"] for e in entries),
            "rollout_exact_rate": sum(e["rollout_exact"] for e in entries) / len(entries),
        }
        results.append({"summary": summary, "examples": entries if args.show else []})
        print(
            f"rule={args.rule} width={width:2d} cell={summary['cell_accuracy']:.2%} "
            f"row={summary['row_exact_rate']:.2%} rollout={summary['rollout_exact_rate']:.2%}"
        )
        if args.show:
            for entry in entries[:1]:
                print("  expected:")
                print("  " + "\n  ".join(entry["expected"]))
                print("  actual:")
                print("  " + "\n  ".join(entry["actual"]))
    output = {
        "checkpoint": args.checkpoint,
        "checkpoint_step": metadata.get("step"),
        "parameters": model.num_parameters(),
        "results": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()

