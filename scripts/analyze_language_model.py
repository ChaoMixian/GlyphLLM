#!/usr/bin/env python3
"""Report vocabulary size and ambiguous bigram transitions."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
source = json.loads((ROOT / "model" / "language-model.json").read_text())
vocabulary: set[str] = set()
starts: dict[str, set[str]] = defaultdict(set)
bigrams: dict[str, set[str]] = defaultdict(set)
for story in source["stories"]:
    tokens = story["tokens"]
    vocabulary.update(tokens)
    for index, token in enumerate(tokens[:-1]):
        starts[token].add(tokens[index + 1])
        if index + 1 < len(tokens) - 1:
            bigrams[f"{token} {tokens[index + 1]}"].add(tokens[index + 2])

ambiguous_starts = {key: values for key, values in starts.items() if len(values) > 1}
ambiguous_bigrams = {key: values for key, values in bigrams.items() if len(values) > 1}
print("stories", len(source["stories"]))
print("vocabulary", len(vocabulary))
print("start transitions", len(starts), "ambiguous", len(ambiguous_starts))
print("bigram transitions", len(bigrams), "ambiguous", len(ambiguous_bigrams))
if ambiguous_bigrams:
    for key, values in list(ambiguous_bigrams.items())[:30]:
        print("  ", key, "=>", sorted(values))
