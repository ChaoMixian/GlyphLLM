"""Load a GlyphGPT checkpoint and roll out local rewrite dynamics."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .rules import text_to_row
from .tokenizer import CharTokenizer


def load_model(checkpoint_path: str | Path, device: torch.device) -> tuple[GPT, CharTokenizer, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = GPTConfig.from_dict(checkpoint["model_config"])
    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, CharTokenizer(checkpoint["tokenizer_chars"]), checkpoint


@torch.inference_mode()
def generate_rows(
    model: GPT,
    tokenizer: CharTokenizer,
    prompt: str,
    rows: int,
    *,
    rule: int,
    use_rule_prompt: bool = True,
) -> str:
    """Greedily generate `rows` fixed-width rows after `prompt`.

    If `use_rule_prompt` is true, the prompt must be `@NNN\\n<row>\\n`.
    """

    ids = tokenizer.encode(prompt)
    if use_rule_prompt:
        lines = prompt.splitlines()
        if len(lines) != 2 or not lines[0].startswith("@") or not lines[0][1:].isdigit():
            raise ValueError("expected prompt format '@NNN\\n<row>\\n'")
        width = len(lines[1])
        if int(lines[0][1:]) != rule:
            raise ValueError("rule argument does not match prompt")
        text_to_row(lines[1])
    else:
        width = len(prompt.splitlines()[-1])
        if prompt.startswith("@"):
            raise ValueError("disable use_rule_prompt only for a raw row prompt")
    generated: list[int] = []
    stop_ids = set(tokenizer.encode("\n"))
    for _ in range(rows):
        for _column in range(width):
            current_ids = ids + generated
            tensor = torch.tensor([current_ids], dtype=torch.long, device=next(model.parameters()).device)
            logits = model(tensor)[0, -1]
            next_id = int(torch.argmax(logits).item())
            generated.append(next_id)
        # Always emit the literal newline token after a complete row so a rare
        # bad prediction inside the row cannot desynchronize decoding.
        newline_id = next(iter(stop_ids))
        generated.append(newline_id)
    return tokenizer.decode(generated)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="artifacts/glyph_gpt.pt")
    parser.add_argument("--rule", type=int, default=110)
    parser.add_argument("--initial")
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    return args


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    model, tokenizer, metadata = load_model(args.checkpoint, device)
    initial = args.initial or "........#..............."
    prompt = f"@{args.rule:03d}\n{initial}\n"
    generated = generate_rows(model, tokenizer, prompt, args.rows, rule=args.rule)
    print(prompt + generated, end="")
    print(
        f"\n# checkpoint step={metadata.get('step')} params={model.num_parameters():,}",
        flush=True,
    )


if __name__ == "__main__":
    main()

