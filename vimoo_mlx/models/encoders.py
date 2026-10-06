"""Qwen2.5-VL text trunk and Glyph ByT5 encoder, with no transformers import."""

import math
import re
import mlx.core as mx
from tokenizers import Tokenizer
from .common import Operations, split_heads, merge_heads, materialize, silu
from ..config import read_json, ModelError

VIDEO_SYSTEM_PROMPT = (
    "You are a helpful assistant. Describe the video by detailing the following aspects: "
    "        1. The main content and theme of the video.         "
    "2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects.         "
    "3. Actions, events, behaviors temporal relationships, physical movement changes of the objects.         "
    "4. background environment, light, style and atmosphere.         "
    "5. camera angles, movements, and transitions used in the video."
)


def format_video_prompt(prompt):
    return f"<|im_start|>system\n{VIDEO_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{prompt or ' '}<|im_end|>\n<|im_start|>assistant\n"


def crop_start(ids, marker):
    for i in range(len(ids) - len(marker) + 1):
        if ids[i : i + len(marker)] == marker:
            return i + len(marker)
    raise ModelError("text_encoder: user marker absent from tokenized prompt")


def glyph_text(prompt):
    values = []
    for first, second in re.findall(r'"(.*?)"|“(.*?)”', prompt):
        value = first or second
        if value not in values:
            values.append(value)
    return "".join(f'Text "{v}". ' for v in values)


def qwen_rope_table(length, dim, theta):
    # Current TI2V runs Qwen in FP16. Its recreated FP32 rotary buffer is
    # cast directly to FP16; the BF16 weight dtype does not round this buffer.
    # Transformers computes phases in FP32, then rounds cos/sin to FP16.
    inv_freq = (1 / theta ** (mx.arange(dim // 2, dtype=mx.float32) / (dim // 2))).astype(mx.float16)
    phase = mx.arange(length, dtype=mx.float32)[:, None] * inv_freq.astype(mx.float32)
    return mx.cos(phase)[None, None].astype(mx.float16), mx.sin(phase)[None, None].astype(mx.float16)


def qwen_rotate(y, cos, sin):
    a, b = mx.split(y, 2, axis=-1)
    # Each product rounds in FP16 before the sum.
    return mx.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


class QwenEncoder(Operations):
    def __init__(self, store, config, tokenizer_dir, backend=None):
        super().__init__(store, backend, dtype=mx.float16)
        self.config = config
        self.tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

    def __call__(self, prompt, progress=None):
        ids = self.tokenizer.encode(format_video_prompt(prompt), add_special_tokens=False).ids
        marker = self.tokenizer.encode("<|im_start|>user\n", add_special_tokens=False).ids
        crop = crop_start(ids, marker)
        # Encode the full prompt without a fixed token budget or padding.
        mask = mx.ones((1, len(ids)), mx.bool_)
        cfg = self.config
        x = self.store.embedding_rows("embed_tokens.weight", ids)[None].astype(mx.float16)
        h, kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        dim = cfg["hidden_size"] // h
        theta = cfg["rope_theta"]
        # Text-only mRoPE has identical time/height/width positions, reducing
        # exactly to ordinary non-interleaved Qwen RoPE.
        cos, sin = qwen_rope_table(len(ids), dim, theta)

        def rope(y):
            return qwen_rotate(y, cos, sin)

        positions = mx.arange(len(ids))
        causal = (positions[:, None] >= positions[None, :])[None, None] & mask[:, None, None, :]
        for i in range(cfg["num_hidden_layers"] - 2):
            p = f"layers.{i}"
            self.store.prefetch(p + ".")
            y = self.backend.rms_norm(x, self.store.get(p + ".input_layernorm.weight"), cfg["rms_norm_eps"])
            q = rope(split_heads(self.linear(p + ".self_attn.q_proj", y), h))
            k = rope(split_heads(self.linear(p + ".self_attn.k_proj", y), kv))
            v = split_heads(self.linear(p + ".self_attn.v_proj", y), kv)
            a = merge_heads(self.attention(q, k, v, mask=causal))
            x = x + self.linear(p + ".self_attn.o_proj", a)
            y = self.backend.rms_norm(x, self.store.get(p + ".post_attention_layernorm.weight"), cfg["rms_norm_eps"])
            y = silu(self.linear(p + ".mlp.gate_proj", y)) * self.linear(p + ".mlp.up_proj", y)
            x = materialize(x + self.linear(p + ".mlp.down_proj", y))
            self.store.clear()
            mx.clear_cache()
            if progress:
                progress("qwen", i + 1, cfg["num_hidden_layers"] - 2)
        # hidden_states[-3]: output after 26 layers, before final RMSNorm.
        return materialize(x[:, crop:].astype(mx.bfloat16)), mask[:, crop:]


def relative_buckets(length, buckets=32, max_distance=128):
    relative = mx.arange(length)[None, :] - mx.arange(length)[:, None]
    half = buckets // 2
    result = (relative > 0).astype(mx.int32) * half
    distance = mx.abs(relative)
    exact = half // 2
    large = exact + (mx.log(mx.maximum(distance, 1) / exact) / math.log(max_distance / exact) * (half - exact)).astype(
        mx.int32
    )
    return result + mx.where(distance < exact, distance, mx.minimum(large, half - 1))


class ByT5Encoder(Operations):
    def __init__(self, store, config, tokenizer_dir, backend=None):
        super().__init__(store, backend, dtype=mx.float32)
        self.config = config
        tc = read_json(tokenizer_dir / "tokenizer_config.json")
        self.special = {v["content"]: int(k) for k, v in tc["added_tokens_decoder"].items()}
        self.pattern = re.compile(
            "(" + "|".join(re.escape(s) for s in sorted(self.special, key=len, reverse=True)) + ")"
        )

    def norm(self, name, x, eps=1e-6):
        return self.backend.rms_norm(x, self.store.get(name + ".weight"), eps)

    def linear(self, name, x, dtype=None, **kwargs):
        # Diffusers restores Glyph's column-major FP32 FFN parameters after
        # loading contiguous safetensors. Its GEMM layout affects rounding.
        return super().linear(name, x, dtype, column_major_weight=".DenseReluDense." in name, **kwargs)

    def encode_ids(self, text):
        ids = []
        for part in self.pattern.split(text):
            ids.extend([self.special[part]] if part in self.special else [b + 3 for b in part.encode("utf-8")])
        if not ids or ids[-1] != 1:
            ids.append(1)
        if len(ids) > 256:
            ids = ids[:255] + [1]
        return ids

    def __call__(self, prompt, progress=None):
        text = glyph_text(prompt)
        cfg = self.config
        if not text:
            return mx.zeros((1, 256, cfg["d_model"]), mx.float32), mx.zeros((1, 256), mx.bool_)
        ids = self.encode_ids(text)
        mask = mx.array([[1] * len(ids) + [0] * (256 - len(ids))], mx.bool_)
        ids += [0] * (256 - len(ids))
        x = self.store.embedding_rows("shared.weight", ids)[None]
        buckets = relative_buckets(
            len(ids), cfg["relative_attention_num_buckets"], cfg["relative_attention_max_distance"]
        )
        bias = self.store.get("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight")[
            buckets
        ].transpose(2, 0, 1)[None]
        bias = bias + mx.where(mask[:, None, None, :], 0.0, -float("inf"))
        for i in range(cfg["num_layers"]):
            p = f"encoder.block.{i}.layer"
            self.store.prefetch(p + ".")
            y = self.norm(p + ".0.layer_norm", x, cfg["layer_norm_epsilon"])
            q, k, v = [
                split_heads(self.linear(p + ".0.SelfAttention." + s, y), cfg["num_heads"]) for s in ("q", "k", "v")
            ]
            x = x + self.linear(p + ".0.SelfAttention.o", merge_heads(self.attention(q, k, v, mask=bias, scale=1.0)))
            y = self.norm(p + ".1.layer_norm", x, cfg["layer_norm_epsilon"])
            projected = self.linear(p + ".1.DenseReluDense.wi_0", y)
            activated = self.gelu(projected, approximate=True)
            y = activated * self.linear(p + ".1.DenseReluDense.wi_1", y)
            x = materialize(x + self.linear(p + ".1.DenseReluDense.wo", y))
            self.store.clear()
            mx.clear_cache()
            if progress:
                progress("byt5", i + 1, cfg["num_layers"])
        x = materialize(self.norm("encoder.final_layer_norm", x, cfg["layer_norm_epsilon"]))
        return x, mask
