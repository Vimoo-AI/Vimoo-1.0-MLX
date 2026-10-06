"""Explicit linear rounding boundaries shared by the current components."""

import mlx.core as mx

from ..backend import Backend


class Operations:
    def __init__(self, store, backend=None, dtype=None, *, adapter=None, adapter_scale=0.5):
        self.store = store
        self.backend = backend or Backend()
        self.dtype = dtype
        self.adapter, self.adapter_scale = adapter, adapter_scale

    def linear(self, name, x, dtype=None, *, separate_bias=False, upcast_bias=False, column_major_weight=False):
        deferred = name + ".projection.weight" in self.store.entries
        projection = name + ".projection" if deferred else name
        weight = self.store.get(projection + ".weight")
        dtype = dtype or self.dtype or weight.dtype
        weight, x = weight.astype(dtype), x.astype(dtype)
        if column_major_weight:
            weight = mx.contiguous(weight.T, allow_col_major=False).T
        flat = x.reshape(-1, x.shape[-1])
        bias = self.store.get(name + ".bias") if name + ".bias" in self.store.entries else None
        y = self.backend.linear(
            flat, weight, None if deferred else bias, separate_bias=separate_bias, upcast_bias=upcast_bias
        )
        if self.adapter is not None and projection + ".lora_A.weight" in self.adapter.entries:
            # Keep the adapter's FP32 masters. Autocast rounds both operands
            # for each matmul; scaling and addition then round in BF16.
            a, b = (
                self.adapter.get(projection + suffix).astype(mx.bfloat16)
                for suffix in (".lora_A.weight", ".lora_B.weight")
            )
            delta = self.backend.linear(self.backend.linear(flat.astype(mx.bfloat16), a), b)
            y = y + delta * mx.array(self.adapter_scale, mx.bfloat16)
        if deferred and bias is not None:
            y = y.astype(mx.float32) + bias.astype(mx.float32) if upcast_bias else y + bias.astype(y.dtype)
        return materialize(y.reshape(*x.shape[:-1], weight.shape[0]))

    def norm(self, name, x, eps=1e-6):
        weight, bias = (self.store.get(name + suffix).astype(x.dtype) for suffix in (".weight", ".bias"))
        y = self.backend.layer_norm(x, weight, bias, eps)
        return y

    def attention(self, q, k, v, mask=None, scale=None):
        return self.backend.attention(q, k, v, mask, scale)

    def gelu(self, x, approximate=False):
        return self.backend.gelu(x, approximate)


def split_heads(x, heads):
    return x.reshape(x.shape[0], x.shape[1], heads, -1).transpose(0, 2, 1, 3)


def merge_heads(x):
    return x.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], -1)


def materialize(x):
    mx.eval(x)
    return x


def silu(x):
    value = x.astype(mx.float32)
    return (value / (1 + mx.exp(-value))).astype(x.dtype)
