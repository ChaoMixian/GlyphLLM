import numpy as np

from glyph_gpt.rules import ELEMENTARY_RULES, rollout, rule_to_bits, step_rule, text_to_row


def test_rule_110_is_known_truth_table() -> None:
    assert 110 in ELEMENTARY_RULES
    # Rule 110: 111->0, 110->1, 101->1, 100->0, 011->1, 010->1, 001->1, 000->0
    # Tuple order is 000, 001, 010, 011, 100, 101, 110, 111.
    assert rule_to_bits(110) == (0, 1, 1, 1, 0, 1, 1, 0)


def test_rule_110_single_cell_glider_smoke() -> None:
    initial = text_to_row("........#...............")
    rows = [initial] + rollout(initial, 110, 3)
    assert ["".join("#" if x else "." for x in row) for row in rows] == [
        "........#...............",
        ".......##...............",
        "......###...............",
        ".....##.#...............",
    ]


def test_rule_90_is_xor() -> None:
    row = np.array([0, 1, 0, 1, 0], dtype=np.uint8)
    assert rule_to_bits(90) == (0, 1, 0, 1, 1, 0, 1, 0)
    assert step_rule(row, 90).tolist() == [1, 0, 0, 0, 1]

