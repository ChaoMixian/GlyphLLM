"""GlyphGPT: a tiny, decoder-only GPT for learned local rewrite rules."""

from .model import GPT, GPTConfig
from .rules import ELEMENTARY_RULES, rule_to_bits, step_rule
from .tokenizer import CharTokenizer

__all__ = [
    "CharTokenizer",
    "ELEMENTARY_RULES",
    "GPT",
    "GPTConfig",
    "rule_to_bits",
    "step_rule",
]

