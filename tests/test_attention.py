"""CPU attention selection with real dense SDPA and stubbed Metal packing/Sol."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from vimoo_mlx.backend import Backend
from vimoo_mlx.models import transformer as transformers


@pytest.mark.parametrize(
    "options,index,timestep,expected",
    [
        ({}, 1, 900.0, "dense"),
        ({}, 23, 30.0, "dense"),
        ({"sol": False}, 1, 900.0, "dense"),
        ({"sol": True}, 0, 1000.0, "dense"),
        ({"sol": True}, 1, 1000.0, "dense"),
        ({"sol": True}, 0, 900.0, "dense"),
        ({"sol": True}, 1, 900.0, "sol"),
        ({"sol": True}, 23, 30.0, "sol"),
    ],
)
def test_block_attention_selection(monkeypatch, options, index, timestep, expected):
    calls = []
    native_dense = mx.fast.scaled_dot_product_attention
    hidden = 128
    store = SimpleNamespace(get=lambda name: mx.ones((hidden,), mx.bfloat16))
    model = transformers.VimooTransformer(store, {"heads_num": 1}, Backend("cpu"), None, 0.5, **options)

    def linear(name, x, dtype=None):
        if name.endswith("_mod.linear"):
            # Activate the attention residual; leave the MLP residual disabled.
            return mx.concatenate([mx.zeros((1, 2 * hidden)), mx.ones((1, hidden)), mx.zeros((1, 3 * hidden))], axis=-1)
        return x

    def pack_qkv(image, text, weights, rope):
        return tuple(mx.concatenate([a, b], axis=2) for a, b in zip(image, text))

    def dense(q, k, v, *, scale):
        assert scale == hidden**-0.5
        assert q.dtype == k.dtype == v.dtype == mx.bfloat16
        calls.append("dense")
        return native_dense(q, k, v, scale=scale)

    def sparse(q, k, v, image_length):
        assert image_length == 2
        assert q.dtype == k.dtype == v.dtype == mx.bfloat16
        calls.append("sol")
        return v

    monkeypatch.setattr(model, "linear", linear)
    monkeypatch.setattr(transformers, "pack_qkv", pack_qkv)
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", dense)
    monkeypatch.setattr(transformers, "sparse_attention", sparse)
    with mx.stream(mx.cpu):
        rng = np.random.default_rng(20261008)
        image = mx.array(rng.standard_normal((1, 2, hidden)).astype(np.float32), mx.bfloat16)
        text = mx.array(rng.standard_normal((1, 1, hidden)).astype(np.float32), mx.bfloat16)
        result = model.block(index, image, text, mx.zeros((1, hidden)), None, mx.ones((1, 1), mx.bool_), timestep)
        assert [value.shape for value in result] == [image.shape, text.shape]
        assert all(bool(mx.all(mx.isfinite(value))) for value in result)
        assert not bool(mx.array_equal(result[0], image))
    assert calls == [expected]
