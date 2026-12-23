import torch

from glyph_gpt.model import GPT, GPTConfig
from glyph_gpt.tokenizer import CharTokenizer


def test_tokenizer_roundtrip() -> None:
    tokenizer = CharTokenizer()
    text = "@110\n.#01\n"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_gpt_shape_and_causality() -> None:
    torch.manual_seed(0)
    config = GPTConfig(vocab_size=15, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=32)
    model = GPT(config).eval()
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    with torch.inference_mode():
        first = model(tokens)
        changed = tokens.clone()
        changed[:, 4] = 9
        second = model(changed)
    assert first.shape == (1, 6, 15)
    # A causal decoder's logits before position 4 must not see token 4.
    assert torch.allclose(first[:, :4], second[:, :4], atol=1e-6)
    assert not torch.allclose(first[:, 4], second[:, 4])


def test_padding_mask_prevents_attention_to_pad() -> None:
    torch.manual_seed(0)
    config = GPTConfig(vocab_size=15, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=32)
    model = GPT(config).eval()
    short = torch.tensor([[1, 2, 3]], dtype=torch.long)
    short_mask = torch.ones_like(short, dtype=torch.bool)
    padded = torch.tensor([[1, 2, 3, 4, 4]], dtype=torch.long)
    padded_mask = torch.tensor([[True, True, True, False, False]])
    with torch.inference_mode():
        a = model(short, short_mask)
        b = model(padded, padded_mask)
    assert torch.allclose(a[0], b[0, :3], atol=1e-6)
