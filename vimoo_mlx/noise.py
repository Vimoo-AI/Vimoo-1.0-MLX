"""CPU BF16 normal sampling compatible with PyTorch's contiguous normal_fill.

MT19937 uses the classic 32-bit seed initialization. BF16 uniforms have eight
random mantissa bits; every Box-Muller intermediate rounds to BF16, including
log, sqrt, sin and cos. Generating FP32 normals then casting is different.
The release's BCFHW tensors always contain a multiple of sixteen elements.
"""

from functools import lru_cache
import math

import numpy as np

from .config import ModelError


def bf16_bits(values):
    words = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((words + np.uint32(0x7FFF) + ((words >> 16) & 1)) >> 16).astype(np.uint16)


def _rounded(values):
    return (bf16_bits(values).astype(np.uint32) << 16).view(np.float32)


@lru_cache(maxsize=1)
def _normal_tables():
    # There are only 256 possible uniform inputs. Scalar libm plus explicit
    # BF16 rounding avoids NumPy's vector transcendental approximations.
    uniform = np.arange(256, dtype=np.float32) / np.float32(256)
    u1 = _rounded(1 - uniform)
    log = _rounded([math.log(float(x)) for x in u1])
    radius = _rounded([math.sqrt(float(x)) for x in _rounded(-2 * log)])
    theta = _rounded(2 * math.pi * uniform.astype(np.float64))
    cosine = _rounded([math.cos(float(x)) for x in theta])
    sine = _rounded([math.sin(float(x)) for x in theta])
    # The final +mean (zero) also canonicalizes negative zero.
    return (
        bf16_bits(radius[:, None] * cosine[None, :] + np.float32(0)),
        bf16_bits(radius[:, None] * sine[None, :] + np.float32(0)),
    )


def cpu_noise_bits(shape, seed):
    """Return contiguous BCFHW BF16 storage without importing Torch or MLX."""
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ModelError("seed must be an integer in [0, 2**64)")
    if len(shape) != 5 or any(type(x) is not int or x <= 0 for x in shape):
        raise ModelError("noise shape must be positive BCFHW dimensions")
    size = math.prod(shape)
    if size % 16:
        raise ModelError("CPU BF16 noise requires a multiple of sixteen elements")
    rng = np.random.RandomState(seed & 0xFFFFFFFF)
    uniforms = (rng.randint(0, 2**32, size=size, dtype=np.uint32) & 255).reshape(-1, 16)
    cosine, sine = _normal_tables()
    result = np.empty(uniforms.shape, dtype=np.uint16)
    result[:, :8] = cosine[uniforms[:, :8], uniforms[:, 8:]]
    result[:, 8:] = sine[uniforms[:, :8], uniforms[:, 8:]]
    return result.reshape(shape)


def initial_latents(shape, seed, latents=None):
    import mlx.core as mx

    if latents is None:
        return mx.array(cpu_noise_bits(shape, seed)).view(mx.bfloat16)
    if not isinstance(latents, mx.array) or latents.shape != shape or latents.dtype != mx.bfloat16:
        raise ModelError(f"latents must be an MLX BF16 array with BCFHW shape {shape}")
    if not bool(mx.all(mx.isfinite(latents))):
        raise ModelError("latents must contain finite values")
    return mx.array(latents)
