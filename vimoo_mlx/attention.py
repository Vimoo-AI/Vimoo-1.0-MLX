"""Fixed native Sol recipe: BF16 buffers and FP32 MMA and accumulation."""

from functools import cache
from pathlib import Path
import re

import mlx.core as mx

from .config import ModelError

METAL = Path(__file__).with_name("metal")


@cache
def steel_header():
    """Use the pinned MLX kernel helpers without vendoring another copy."""
    include = Path(mx.__file__).parent / "include"
    visited = set()

    def expand(name):
        if name in visited:
            return ""
        visited.add(name)
        source = (include / name).read_text().replace("#pragma once", "")
        return re.sub(r'#include "([^"]+)"', lambda match: expand(match[1]), source)

    header = expand("mlx/backend/metal/kernels/steel/attn/loader.h")
    header += expand("mlx/backend/metal/kernels/steel/attn/mma.h")
    header += "using namespace mlx::steel;\n"
    for name, expression in {"Max": "metal::max(x, y)", "Sum": "x + y", "Mul": "x * y", "Div": "x / y"}.items():
        header += (
            f"struct {name}Op {{template<typename T> METAL_FUNC static T apply(T x,T y) {{return {expression};}}}};\n"
        )
    return header + (METAL / "sol_attn.h").read_text()


@cache
def kernel(name):
    inputs, outputs = {
        "qkv_pack": (
            ("qi", "ki", "vi", "qt", "kt", "vt", "qiw", "kiw", "qtw", "ktw", "cosine", "sine"),
            ("qout", "kout", "vout"),
        ),
        "sol_summary": (("q", "k", "v"), ("qc", "kc", "vc")),
        "sol_stats": (("kc",), ("stats",)),
        "sol_threshold": (("qc", "stats"), ("th",)),
        "sol_attn": (("q", "k", "v", "qc", "kc", "vc", "th"), ("out",)),
    }[name]
    return mx.fast.metal_kernel(
        name=name,
        input_names=list(inputs),
        output_names=list(outputs),
        source=(METAL / f"{name}.metal").read_text(),
        header=steel_header() if name == "sol_attn" else "",
        ensure_row_contiguous=name != "qkv_pack",
    )


def pack_qkv(image, text, weights, rope):
    """Normalize Q/K, rotate image tokens and pack both branches head-first."""
    _, heads, ni, dim = image[0].shape
    if image[0].shape[0] != 1 or dim != 128:
        raise ModelError("QKV packing requires [1,heads,tokens,128] projections")
    nt = text[0].shape[2]
    shape = (1, heads, ni + nt, dim)
    return kernel("qkv_pack")(
        inputs=[*image, *text, *(w.astype(mx.float32) for w in weights), *rope],
        template=[("H", heads), ("NI", ni), ("NT", nt)],
        grid=(heads * (ni + nt) * 32, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shape] * 3,
        output_dtypes=[mx.bfloat16] * 3,
    )


def sparse_attention(q, k, v, image_length):
    if (
        q.ndim != 4
        or q.shape[0] != 1
        or q.shape[-1] != 128
        or k.shape != q.shape
        or v.shape != q.shape
        or any(x.dtype != mx.bfloat16 for x in (q, k, v))
    ):
        raise ModelError("Sol requires matching BF16 [1,heads,tokens,128] inputs")
    _, heads, length, _ = q.shape
    blocks = (length + 63) // 64
    # The native kernel encodes tau=-0.412 as -412 + 100000.
    template = [("L", length), ("H", heads), ("NB", blocks), ("SINK", image_length // 64), ("TAU_MILLI", 99588)]

    def run(name, inputs, shapes, dtypes, size, group=128):
        return kernel(name)(
            inputs=inputs,
            template=template,
            grid=(size, 1, 1),
            threadgroup=(group, 1, 1),
            output_shapes=shapes,
            output_dtypes=dtypes,
        )

    shape = (1, heads, blocks, 128)
    qc, kc, vc = run(
        "sol_summary", [q, k, v], [shape] * 3, [mx.float32, mx.bfloat16, mx.bfloat16], heads * blocks * 128
    )
    (stats,) = run("sol_stats", [kc], [(heads, 256)], [mx.float32], heads * 128)
    (threshold,) = run("sol_threshold", [qc, stats], [(heads, blocks)], [mx.float32], heads * blocks)
    (out,) = run(
        "sol_attn", [q, k, v, qc, kc, vc, threshold], [q.shape], [mx.bfloat16], heads * ((length + 31) // 32) * 128, 128
    )
    return out
