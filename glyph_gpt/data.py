"""On-the-fly Rule 110/ECA trajectory dataset."""

from __future__ import annotations

from dataclasses import dataclass
import random

import numpy as np
import torch

from .rules import ELEMENTARY_RULES, rollout, row_to_text
from .tokenizer import PAD_TOKEN, CharTokenizer


@dataclass
class Batch:
    input_ids: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor

    def to(self, device: torch.device) -> "Batch":
        return Batch(
            self.input_ids.to(device),
            self.labels.to(device),
            self.attention_mask.to(device),
        )


class RuleDataset:
    """Infinite synthetic corpus of exact deterministic rollouts."""

    def __init__(
        self,
        tokenizer: CharTokenizer,
        *,
        rules: tuple[int, ...] = ELEMENTARY_RULES,
        min_width: int = 12,
        max_width: int = 28,
        max_horizon: int = 6,
        seed: int = 0,
    ) -> None:
        if min_width < 3 or max_width < min_width or max_horizon < 1:
            raise ValueError("invalid dataset dimensions")
        self.tokenizer = tokenizer
        self.rules = rules
        self.min_width = min_width
        self.max_width = max_width
        self.max_horizon = max_horizon
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    def _one_example(self, *, fixed_width: int | None = None, fixed_rule: int | None = None) -> tuple[list[int], list[int]]:
        width = fixed_width if fixed_width is not None else self.rng.randint(self.min_width, self.max_width)
        rule = fixed_rule if fixed_rule is not None else self.rng.choice(self.rules)
        horizon = self.rng.randint(1, self.max_horizon)
        initial = self.np_rng.integers(0, 2, size=width, dtype=np.uint8)
        target_rows = rollout(initial, rule, horizon)
        prefix = f"@{rule:03d}\n{row_to_text(initial)}\n"
        target = "".join(f"{row_to_text(row)}\n" for row in target_rows)
        prefix_ids = self.tokenizer.encode(prefix)
        target_ids = self.tokenizer.encode(target)
        # Next-token inputs/targets are shifted by one position.
        inputs = prefix_ids + target_ids[:-1]
        labels = [-100] * (len(prefix_ids) - 1) + target_ids
        return inputs, labels

    def batch(self, batch_size: int, *, device: torch.device | None = None) -> Batch:
        examples = [self._one_example() for _ in range(batch_size)]
        max_len = max(len(inputs) for inputs, _ in examples)
        input_ids = torch.full((batch_size, max_len), PAD_TOKEN, dtype=torch.long)
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
        for row, (inputs, targets) in enumerate(examples):
            length = len(inputs)
            input_ids[row, :length] = torch.tensor(inputs, dtype=torch.long)
            labels[row, :length] = torch.tensor(targets, dtype=torch.long)
            attention_mask[row, :length] = True
        output = Batch(input_ids, labels, attention_mask)
        return output.to(device) if device is not None else output

    def examples_for_rule(self, rule: int, count: int) -> list[tuple[str, str]]:
        """Small deterministic corpus for sanity checks and unit tests."""

        width = self.min_width
        initial = self.np_rng.integers(0, 2, size=width, dtype=np.uint8)
        prefix = f"@{rule:03d}\n{row_to_text(initial)}\n"
        target = "".join(f"{row_to_text(row)}\n" for row in rollout(initial, rule, count))
        return [(prefix, target)]

