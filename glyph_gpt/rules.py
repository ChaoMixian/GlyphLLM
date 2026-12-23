"""Elementary cellular automata used as tiny parallel rewrite languages."""

from __future__ import annotations

import numpy as np


# A useful mix of simple logic gates, chaotic rules, identity, and Rule 110.
# Rule 110 is the conspicuous universal member of the elementary rules.
ELEMENTARY_RULES: tuple[int, ...] = (0, 30, 90, 110, 150, 184, 204, 255)


def rule_to_bits(rule: int) -> tuple[int, ...]:
    """Return outputs indexed by the integer value of neighbourhood ABC.

    Index 0 is 000, index 1 is 001, ..., index 7 is 111. In an elementary
    cellular automaton, bit ``n`` of the rule number is the output for
    neighbourhood ``n`` (for example, bit 7 handles 111 and bit 0 handles 000).
    """

    if not 0 <= rule <= 255:
        raise ValueError("an elementary rule must be in [0, 255]")
    return tuple((rule >> neighbourhood) & 1 for neighbourhood in range(8))


def step_rule(row: np.ndarray, rule: int) -> np.ndarray:
    """Apply one elementary rule with a zero-filled (quiet) boundary."""

    row = np.asarray(row, dtype=np.uint8)
    if row.ndim != 1:
        raise ValueError("row must be one-dimensional")
    bits = rule_to_bits(rule)
    left = np.pad(row[:-1], (1, 0), constant_values=0)
    center = row
    right = np.pad(row[1:], (0, 1), constant_values=0)
    neighbourhood = (left << 2) | (center << 1) | right
    table = np.asarray(bits, dtype=np.uint8)
    return table[neighbourhood]


def row_to_text(row: np.ndarray) -> str:
    return "".join("#" if int(cell) else "." for cell in row)


def text_to_row(text: str) -> np.ndarray:
    if not text or any(ch not in ".#" for ch in text):
        raise ValueError("a row must contain only '.' and '#'")
    return np.fromiter((ch == "#" for ch in text), dtype=np.uint8, count=len(text))


def rollout(initial: np.ndarray, rule: int, rows: int) -> list[np.ndarray]:
    """Return `rows` successive rows after `initial`."""

    if rows < 0:
        raise ValueError("rows must be non-negative")
    result: list[np.ndarray] = []
    current = np.asarray(initial, dtype=np.uint8).copy()
    for _ in range(rows):
        current = step_rule(current, rule)
        result.append(current.copy())
    return result


def prompt_and_target(initial: np.ndarray, rule: int, horizon: int) -> tuple[str, str]:
    """Create the exact training/evaluation split for one rollout."""

    prefix = f"@{rule:03d}\n{row_to_text(initial)}\n"
    target_rows = rollout(initial, rule, horizon)
    target = "".join(f"{row_to_text(row)}\n" for row in target_rows)
    return prefix, target

