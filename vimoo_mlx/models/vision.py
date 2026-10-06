"""Native SigLIP vision tower for Vimoo reference-image conditioning."""

import mlx.core as mx

from .common import Operations, split_heads, merge_heads, materialize
from ..config import ModelError


class SiglipVisionEncoder(Operations):
    def __init__(self, store, config, backend=None):
        super().__init__(store, backend, dtype=mx.float16)
        self.config = config

    def __call__(self, pixels, progress=None):
        cfg = self.config
        if pixels.shape != (1, cfg["image_size"], cfg["image_size"], 3):
            raise ModelError("SigLIP expects one preprocessed NHWC image")
        # The source rounds original weights through BF16 before FP16 execution.
        original = self.store

        class VisionStore:
            entries = original.entries

            def get(self, key):
                return original.get(key).astype(mx.bfloat16).astype(mx.float16)

        self.store = VisionStore()
        try:
            p = "vision_model."
            weight = self.store.get(p + "embeddings.patch_embedding.weight").transpose(0, 2, 3, 1)
            bias = self.store.get(p + "embeddings.patch_embedding.bias")
            x = self.backend.mixed_conv(pixels, weight, bias, mx.float16, stride=cfg["patch_size"])
            x = x.reshape(1, -1, cfg["hidden_size"])
            x = x + self.store.get(p + "embeddings.position_embedding.weight")[None]
            for i in range(cfg["num_hidden_layers"]):
                name = p + f"encoder.layers.{i}"
                original.prefetch(name + ".")
                h = self.norm(name + ".layer_norm1", x, cfg["layer_norm_eps"])
                q, k, v = [
                    split_heads(self.linear(name + ".self_attn." + part + "_proj", h), cfg["num_attention_heads"])
                    for part in ("q", "k", "v")
                ]
                x = x + self.linear(name + ".self_attn.out_proj", merge_heads(self.attention(q, k, v)))
                h = self.norm(name + ".layer_norm2", x, cfg["layer_norm_eps"])
                h = self.linear(name + ".mlp.fc1", h)
                h = self.gelu(h, approximate=True)
                x = materialize(x + self.linear(name + ".mlp.fc2", h))
                original.clear()
                mx.clear_cache()
                if progress:
                    progress("vision", i + 1, cfg["num_hidden_layers"])
            return materialize(self.norm(p + "post_layernorm", x, cfg["layer_norm_eps"]))
        finally:
            self.store = original
            original.clear()
