"""Full-prompt Qwen encoding without a generation token budget."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from vimoo_mlx.models.encoders import QwenEncoder


@pytest.mark.parametrize("tokens", [3, 1800])
def test_qwen_encodes_all_prompt_tokens_without_padding(tokens):
    marker = [11, 12]
    ids = [9, *marker, *range(100, 100 + tokens), 8]
    embedded = []

    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return SimpleNamespace(ids=marker if text == "<|im_start|>user\n" else ids)

    class Store:
        def embedding_rows(self, name, token_ids):
            embedded.extend(token_ids)
            return mx.array(np.repeat(np.asarray(token_ids)[:, None], 4, axis=1))

    encoder = object.__new__(QwenEncoder)
    encoder.tokenizer = Tokenizer()
    encoder.store = Store()
    # Zero transformer layers isolates preprocessing and the returned condition.
    encoder.config = dict(
        num_attention_heads=1, num_key_value_heads=1, hidden_size=4, rope_theta=10000, num_hidden_layers=2
    )
    with mx.stream(mx.cpu):
        result, mask = encoder("prompt")
        assert embedded == ids
        assert result.shape == (1, tokens + 1, 4)
        assert mask.shape == (1, tokens + 1)
        assert bool(mx.all(mask))
        assert bool(mx.all(result[0, -1] == 8))
