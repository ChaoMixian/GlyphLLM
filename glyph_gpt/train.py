"""Train GlyphGPT on synthetic local-rule trajectories."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import RuleDataset
from .model import GPT, GPTConfig
from .tokenizer import CharTokenizer


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def learning_rate_at(step: int, total_steps: int, peak_lr: float, warmup: int = 100) -> float:
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    minimum = peak_lr * 0.05
    return minimum + 0.5 * (peak_lr - minimum) * (1 + math.cos(math.pi * progress))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=384)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--min-width", type=int, default=12)
    parser.add_argument("--max-width", type=int, default=28)
    parser.add_argument("--max-horizon", type=int, default=6)
    parser.add_argument("--seed", type=int, default=110)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="artifacts/glyph_gpt.pt")
    return parser.parse_args()


def evaluate_loss(model: GPT, dataset: RuleDataset, batches: int, device: torch.device) -> float:
    was_training = model.training
    model.eval()
    losses: list[float] = []
    with torch.inference_mode():
        for _ in range(batches):
            batch = dataset.batch(64, device=device)
            logits = model(batch.input_ids, batch.attention_mask)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), batch.labels.reshape(-1), ignore_index=-100
            )
            losses.append(float(loss.item()))
    model.train(was_training)
    return sum(losses) / len(losses)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)
    tokenizer = CharTokenizer()
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        d_ff=args.d_ff,
        max_seq_len=args.max_seq_len,
    )
    model = GPT(config).to(device)
    train_dataset = RuleDataset(
        tokenizer,
        min_width=args.min_width,
        max_width=args.max_width,
        max_horizon=args.max_horizon,
        seed=args.seed,
    )
    validation_dataset = RuleDataset(
        tokenizer,
        min_width=args.min_width,
        max_width=args.max_width,
        max_horizon=args.max_horizon,
        seed=args.seed + 10_000,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    print(
        f"device={device} params={model.num_parameters():,} "
        f"non_embedding={model.num_parameters(non_embedding=True):,}",
        flush=True,
    )
    started = time.perf_counter()
    running_loss = 0.0
    running_count = 0
    history: list[dict] = []
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.train()
    for step in range(args.steps):
        lr = learning_rate_at(step, args.steps, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        batch = train_dataset.batch(args.batch_size, device=device)
        logits = model(batch.input_ids, batch.attention_mask)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), batch.labels.reshape(-1), ignore_index=-100
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running_loss += float(loss.item())
        running_count += 1
        if (step + 1) % 50 == 0:
            elapsed = time.perf_counter() - started
            print(
                f"step {step + 1:4d}/{args.steps} train_loss={running_loss / running_count:.4f} "
                f"lr={lr:.2e} elapsed={elapsed:.1f}s",
                flush=True,
            )
            running_loss = 0.0
            running_count = 0
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            validation_loss = evaluate_loss(model, validation_dataset, args.eval_batches, device)
            elapsed = time.perf_counter() - started
            record = {
                "step": step + 1,
                "train_loss": float(loss.item()),
                "validation_loss": validation_loss,
                "elapsed_seconds": elapsed,
            }
            history.append(record)
            print(f"eval step={step + 1} validation_loss={validation_loss:.4f}", flush=True)
            checkpoint = {
                "model_state": model.state_dict(),
                "model_config": config.to_dict(),
                "tokenizer_chars": tokenizer.chars,
                "args": vars(args),
                "step": step + 1,
                "validation_loss": validation_loss,
                "history": history,
            }
            temporary = out_path.with_suffix(out_path.suffix + ".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(out_path)
    print(f"saved {out_path} ({model.num_parameters():,} parameters)", flush=True)


if __name__ == "__main__":
    main()

