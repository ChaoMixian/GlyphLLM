import torch
from torch import nn

from glyph_gpt.generate import generate_rows
from glyph_gpt.tokenizer import CharTokenizer


class LengthIndexedModel(nn.Module):
    """Emit a known continuation indexed by the current context length."""

    def __init__(self, prompt_length: int, predictions: dict[int, int], vocab_size: int) -> None:
        super().__init__()
        self.prompt_length = prompt_length
        self.predictions = predictions
        self.vocab_size = vocab_size
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(tokens.shape[0], tokens.shape[1], self.vocab_size, device=tokens.device)
        step = tokens.shape[1] - self.prompt_length
        if step in self.predictions:
            logits[:, -1, self.predictions[step]] = 10.0
        return logits


def test_generate_rows_refreshes_context_after_each_character() -> None:
    tokenizer = CharTokenizer()
    prompt = "@110\n.#\n"
    expected = "##\n.#\n"
    # The helper appends each row's newline itself, so the fake model predicts
    # only the two cells of each row at the resulting context lengths.
    predictions = {
        0: tokenizer.encode("#")[0],
        1: tokenizer.encode("#")[0],
        3: tokenizer.encode(".")[0],
        4: tokenizer.encode("#")[0],
    }
    model = LengthIndexedModel(
        len(tokenizer.encode(prompt)), predictions, tokenizer.vocab_size
    )
    actual = generate_rows(model, tokenizer, prompt, 2, rule=110)
    assert actual == expected

