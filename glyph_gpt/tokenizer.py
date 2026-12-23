"""A deliberately tiny character tokenizer shared by training and inference."""

from __future__ import annotations

from dataclasses import dataclass


PAD_TOKEN = 0


@dataclass(frozen=True)
class CharTokenizer:
    """ASCII character tokenizer with a reserved padding id."""

    chars: str = "0123456789@\n.#"

    def __post_init__(self) -> None:
        if len(set(self.chars)) != len(self.chars):
            raise ValueError("tokenizer alphabet contains duplicate characters")
        if any(ch in self.chars for ch in ("\x00",)):
            raise ValueError("reserved control character in alphabet")
        char_to_id = {ch: i for i, ch in enumerate(self.chars, start=1)}
        object.__setattr__(self, "char_to_id", char_to_id)
        object.__setattr__(self, "id_to_char", {i: ch for ch, i in char_to_id.items()})

    @property
    def vocab_size(self) -> int:
        return len(self.chars) + 1

    def encode(self, text: str) -> list[int]:
        try:
            return [self.char_to_id[ch] for ch in text]
        except KeyError as exc:
            raise ValueError(f"character {exc.args[0]!r} is outside the tokenizer alphabet") from exc

    def decode(self, ids: list[int], *, skip_pad: bool = True) -> str:
        output: list[str] = []
        for token_id in ids:
            if token_id == PAD_TOKEN:
                if not skip_pad:
                    output.append("\x00")
                continue
            try:
                output.append(self.id_to_char[int(token_id)])
            except KeyError as exc:
                raise ValueError(f"unknown token id {token_id}") from exc
        return "".join(output)

