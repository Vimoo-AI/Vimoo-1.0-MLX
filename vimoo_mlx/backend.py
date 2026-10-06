"""MLX operators used by the Apple Silicon pipeline and CPU glyph encoder."""

import mlx.core as mx
import mlx.nn as nn

from .config import ModelError


@mx.compile
def metal_gelu(x, approximate=False):
    fn = nn.gelu_approx if approximate else nn.gelu
    return fn(x.astype(mx.float32)).astype(x.dtype)


class Backend:
    def __init__(self, device="gpu"):
        if device not in ("gpu", "cpu"):
            raise ModelError("device must be gpu or cpu")
        if device == "gpu" and not mx.metal.is_available():
            raise ModelError("MLX Metal backend is unavailable")
        self.device = mx.gpu if device == "gpu" else mx.cpu
        self.kind = "metal" if device == "gpu" else "cpu"

    def info(self):
        return {
            "backend": self.kind,
            "mlx": mx.__version__,
            "device": mx.device_info() if self.kind == "metal" else {"device_name": "CPU"},
        }

    def linear(self, flat, weight, bias=None, *, separate_bias=False, upcast_bias=False):
        dtype = flat.dtype
        # A duplicated single BF16 Metal row selects GEMM accumulation.
        duplicate = self.kind == "metal" and dtype == mx.bfloat16 and flat.shape[0] == 1
        if duplicate:
            flat = mx.concatenate([flat, flat], axis=0)
        if bias is not None and not (separate_bias or upcast_bias):
            value = mx.addmm(bias.astype(dtype), flat, weight.T)
        else:
            value = flat @ weight.T
            if bias is not None:
                value = (
                    value.astype(mx.float32) + bias.astype(mx.float32) if upcast_bias else value + bias.astype(dtype)
                )
        return value[:1] if duplicate else value

    def attention(self, q, k, v, mask=None, scale=None):
        scale = q.shape[-1] ** -0.5 if scale is None else scale
        dtype = q.dtype
        if self.kind == "metal" and dtype == mx.bfloat16:
            q, k, v = (x.astype(mx.float16) for x in (q, k, v))
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask).astype(dtype)

    def layer_norm(self, x, weight=None, bias=None, eps=1e-6):
        return mx.fast.layer_norm(x, weight, bias, eps)

    def rms_norm(self, x, weight, eps):
        value = x.astype(mx.float32)
        normalized = (value * mx.rsqrt(mx.mean(mx.square(value), axis=-1, keepdims=True) + eps)).astype(x.dtype)
        return normalized * weight.astype(x.dtype)

    def channel_norm(self, x):
        return mx.sqrt(mx.sum(mx.square(x.astype(mx.float32)), axis=-1, keepdims=True))

    def gelu(self, x, approximate=False):
        if self.kind == "metal":
            return metal_gelu(x, approximate)
        fn = nn.gelu_approx if approximate else nn.gelu
        return fn(x.astype(mx.float32)).astype(x.dtype)

    def conv(self, x, weight, padding=0, stride=1):
        return (mx.conv2d if weight.ndim == 4 else mx.conv3d)(x, weight, padding=padding, stride=stride)

    def mixed_conv(self, x, weight, bias, dtype, padding=0, stride=1):
        x, weight, bias = (value.astype(dtype) for value in (x, weight, bias))
        if self.kind == "metal" and dtype == mx.bfloat16:
            value = self.conv(x.astype(mx.float16), weight.astype(mx.float16), padding, stride).astype(dtype)
        else:
            value = self.conv(x.astype(mx.float32), weight.astype(mx.float32), padding, stride).astype(dtype)
        return value + bias
