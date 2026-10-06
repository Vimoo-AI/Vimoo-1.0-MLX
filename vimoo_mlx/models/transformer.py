"""Lite TI2V Transformer using native Diffusers tensor names."""

import math

import mlx.core as mx
import numpy as np

from .common import Operations, materialize, merge_heads, silu, split_heads
from ..attention import pack_qkv, sparse_attention
from ..config import ModelError


def rope_table(grid, latent_shape, config, fps):
    axes = []
    scale = max(1.0, math.sqrt(latent_shape[1] * latent_shape[2] / config["rope_spatial_interpolation_ref_area"]))
    scale = 1 + (scale - 1) * config["rope_spatial_interpolation_strength"]
    for axis, (length, patch) in enumerate(zip(grid, config["patch_size"])):
        pos = mx.arange(length, dtype=mx.float32) * patch
        if axis == 0:
            ratio = (
                1
                + (fps / config["rope_temporal_interpolation_ref_fps"] - 1)
                * config["rope_spatial_interpolation_strength"]
            )
            pos = pos / mx.array(ratio, mx.float32)
        axes.append(pos)
    grids = mx.meshgrid(*axes, indexing="ij")
    phases = []
    for axis, dim in enumerate(config["rope_dim_list"]):
        # The exponent is pair_index / dim, not pair_index / (dim/2).
        # Torch's division by a Python scalar multiplies by its rounded FP32
        # reciprocal. A GPU tensor division changes spatial rotary phases.
        exponent = mx.arange(0, dim, 2, dtype=mx.float32) * mx.array(1 / dim, mx.float32)
        freq = 1 / (config["rope_theta"] ** exponent)
        if axis:
            pair_pos = mx.linspace(0, 1, dim // 2, dtype=mx.float32)
            mix = mx.clip((pair_pos - 0.25) / 0.5, 0, 1)
            freq = freq / (1 + (scale - 1) * mix)
        phases.append(grids[axis].reshape(-1, 1) * freq)
    phase = mx.concatenate(phases, axis=-1)[None, None]
    return mx.cos(phase), mx.sin(phase)


def fold_patches(x):
    b, t, h, w, d = x.shape
    return (
        x.reshape(b, t, h // 2, 2, w // 2, 2, d)
        .transpose(0, 1, 2, 4, 3, 5, 6)
        .reshape(b, t * (h // 2) * (w // 2), 4 * d)
    )


def unfold_patches(x, grid):
    b, _, _, d = x.shape
    t, h, w = grid
    return x.reshape(b, t, h, w, 2, 2, d).transpose(0, 6, 1, 2, 4, 3, 5).reshape(b, d, t, h * 2, w * 2)


@mx.compile
def modulate(x, shift, scale, observed_mask=None):
    if observed_mask is not None:
        shift = mx.where(observed_mask, shift[1][:, None], shift[0][:, None])
        scale = mx.where(observed_mask, scale[1][:, None], scale[0][:, None])
    else:
        shift, scale = shift[:, None], scale[:, None]
    return (x.astype(mx.float32) * (1 + scale.astype(mx.float32)) + shift.astype(mx.float32)).astype(x.dtype)


@mx.compile
def gated_add(residual, update, gate, observed_mask=None):
    gate = mx.where(observed_mask, gate[1][:, None], gate[0][:, None]) if observed_mask is not None else gate[:, None]
    return (residual.astype(mx.float32) + update.astype(mx.float32) * gate.astype(mx.float32)).astype(residual.dtype)


class VimooTransformer(Operations):
    def __init__(self, store, config, backend, adapter, adapter_scale, *, sol=False):
        super().__init__(store, backend, adapter=adapter, adapter_scale=adapter_scale)
        self.config, self.heads = config, config["heads_num"]
        self.sol = sol

    def linear(self, name, x, dtype=None):
        upcast = name.startswith("double_blocks.") and (".out_proj" in name or ".attn.to_out." in name)
        fused = name.endswith(".attn.to_qkv") or name.rsplit(".", 1)[-1] in (
            "to_q",
            "to_k",
            "to_v",
            "add_q_proj",
            "add_k_proj",
            "add_v_proj",
        )
        value = super().linear(name, x, dtype, separate_bias=not fused, upcast_bias=upcast)
        return value

    def norm(self, name, x, eps=1e-6):
        # Normalize in FP32; round at the next projection.
        value = super().norm(name, x.astype(mx.float32), eps)
        return value

    def time_vector(self, name, timestep):
        times = np.asarray(timestep, np.float32).reshape(-1)
        freqs = np.exp(-math.log(10000) * np.arange(128, dtype=np.float64) / 128)
        phase = times.astype(np.float64)[:, None] * freqs
        embedded = mx.array(np.concatenate([np.cos(phase), np.sin(phase)], axis=-1).astype(np.float32))
        return self.linear(name + ".mlp.2", silu(self.linear(name + ".mlp.0", embedded, mx.float32)), mx.float32)

    def tag(self, states, kind):
        return states + self.store.get("condition_embedder.cond_type_embedding.weight")[kind]

    def refine_text(self, states, mask, timestep):
        p = "condition_embedder.txt_in"
        states = states.astype(mx.bfloat16)
        mask_f = mask.astype(mx.float32)[..., None]
        # Autocast promotes the sum and division; round only at c_embedder.
        context = mx.sum(states.astype(mx.float32) * mask_f, axis=1) / mx.sum(mask_f, axis=1)
        c = self.time_vector(p + ".t_embedder", timestep) + self.linear(
            p + ".c_embedder.linear_2", silu(self.linear(p + ".c_embedder.linear_1", context.astype(states.dtype)))
        )
        x = self.linear(p + ".input_embedder", states)
        valid = mx.concatenate([mx.ones_like(mask[:, :1]), mask[:, 1:]], axis=1).astype(mx.bool_)
        for i in range(2):
            t = p + f".individual_token_refiner.blocks.{i}"
            a, b = mx.split(self.linear(t + ".adaLN_modulation.1", silu(c)), 2, axis=-1)
            q, k, v = mx.split(self.linear(t + ".attn.to_qkv", self.norm(t + ".norm1", x)), 3, axis=-1)
            h = merge_heads(
                self.attention(*(split_heads(z, self.heads) for z in (q, k, v)), mask=valid[:, None, None, :])
            )
            x = gated_add(x, self.linear(t + ".attn.to_out", h), a)
            h = self.linear(t + ".mlp.out_proj", silu(self.linear(t + ".mlp.in_proj", self.norm(t + ".norm2", x))))
            x = materialize(gated_add(x, h, b))
        return self.tag(x, 0)

    def map_glyph(self, states):
        p = "condition_embedder.byt5_in"
        x = self.norm(p + ".layernorm", states.astype(mx.bfloat16))
        x = self.gelu(self.linear(p + ".fc1", x))
        x = self.gelu(self.linear(p + ".fc2", x))
        return self.tag(self.linear(p + ".fc3", x), 1)

    def conditioning(self, states, mask, glyph, glyph_mask, timestep, vision_states=None):
        p = "condition_embedder"
        vec = self.time_vector(p + ".time_in", timestep)
        text = self.refine_text(states, mask, timestep)
        glyph = self.map_glyph(glyph)
        text = mx.concatenate([glyph, text], axis=1)
        text_mask = mx.concatenate([glyph_mask, mask], axis=1).astype(mx.bool_)
        text = text * text_mask[..., None].astype(text.dtype)
        batch = text.shape[0]
        if vision_states is None:
            vision_states = mx.zeros(
                (batch, self.config["vision_num_semantic_tokens"], self.config["vision_states_dim"]), mx.bfloat16
            )
            vision_mask = mx.zeros(vision_states.shape[:2], mx.bool_)
        else:
            vision_mask = mx.ones(vision_states.shape[:2], mx.bool_)
        v = self.norm(p + ".vision_in.norm_in", vision_states.astype(mx.bfloat16))
        v = self.linear(p + ".vision_in.linear_1", v, mx.bfloat16)
        v = self.gelu(v)
        v = self.linear(p + ".vision_in.linear_2", v, mx.bfloat16)
        v = self.norm(p + ".vision_in.norm_out", v.astype(mx.float32))
        v = self.tag(v * vision_mask[..., None], 2)
        text = mx.concatenate([v, text], axis=1)
        text_mask = mx.concatenate([vision_mask, text_mask], axis=1).astype(mx.bool_)
        # Stable sort exactly retains vision -> glyph -> Qwen order among
        # valid and padded tokens, including non-prefix masks.
        order = mx.argsort(
            mx.arange(text_mask.shape[1])[None] - text_mask.astype(mx.int32) * text_mask.shape[1], axis=1
        )
        text = mx.take_along_axis(text, order[..., None], axis=1)
        text_mask = mx.take_along_axis(text_mask, order, axis=1)
        # Masked keys never contribute to valid queries. After the stable
        # partition, drop only the suffix that is padding in every batch row.
        valid_length = int(mx.max(mx.sum(text_mask, axis=1)).item())
        text, text_mask = text[:, :valid_length], text_mask[:, :valid_length]
        return vec, materialize(text), text_mask

    def patch_embed(self, latent, condition):
        b, c, t, h, w = latent.shape
        if condition.shape != (b, c + 1, t, h, w):
            raise ModelError("condition must contain latent channels and one mask channel")
        x = mx.concatenate([latent, condition.astype(latent.dtype)], axis=1)
        x = mx.pad(x, [(0, 0), (0, 0), (0, 0), (0, h % 2), (0, w % 2)]).transpose(0, 2, 3, 4, 1).astype(mx.float32)
        weight = self.store.get("img_in.proj.weight").reshape(self.config["hidden_size"], 2 * c + 1)
        x = mx.addmm(self.store.get("img_in.proj.bias"), x, weight.T)
        x = self.linear("img_in.patch_merge", fold_patches(x), mx.float32).astype(latent.dtype)
        return materialize(x), (t, (h + 1) // 2, (w + 1) // 2)

    def qkv(self, base, names, x):
        return [split_heads(self.linear(base + "." + name, x), self.heads) for name in names]

    def block(self, index, image, text, vec, rope, text_mask, timestep, observed_mask=None):
        base, branches = f"double_blocks.{index}", []
        for side, x in (("img", image), ("txt", text)):
            vector = vec[0] if observed_mask is not None and side == "txt" else vec
            mods = mx.split(
                self.linear(base + f".{side}_mod.linear", vector, mx.float32).astype(mx.bfloat16), 6, axis=-1
            )
            normalized = self.backend.layer_norm(x)
            h = modulate(normalized, mods[0], mods[1], observed_mask if side == "img" else None).astype(mx.bfloat16)
            names = ("to_q", "to_k", "to_v") if side == "img" else ("add_q_proj", "add_k_proj", "add_v_proj")
            q, k, v = self.qkv(base + ".attn", names, h)
            branches.append(((q, k, v), mods))
        weights = [
            self.store.get(base + ".attn." + norm + "." + name)
            for norm in ("norm_qk", "norm_added_qk")
            for name in ("query_weight", "key_weight")
        ]
        q, k, v = pack_qkv(branches[0][0], branches[1][0], weights, rope)
        # Single-input conditioning has compact, valid keys. Optional Sol
        # keeps the first step and block 0 dense, with BF16 operands.
        attended = (
            mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5)
            if not self.sol or index == 0 or timestep == 1000.0
            else sparse_attention(q, k, v, image.shape[1])
        )
        joined = materialize(merge_heads(attended))
        mods = [item[1] for item in branches]
        del q, k, v, branches, h, attended
        outputs = []
        for j, (side, x) in enumerate((("img", image), ("txt", text))):
            m, observed = mods[j], observed_mask if side == "img" else None
            part = joined[:, : image.shape[1]] if j == 0 else joined[:, image.shape[1] :]
            part = mx.contiguous(part)
            name = "to_out.0" if j == 0 else "to_add_out"
            h = self.linear(base + ".attn." + name, part)
            if side == "txt":
                h = h * text_mask[..., None].astype(h.dtype)
            x = gated_add(x, h, m[2], observed)
            normalized = self.backend.layer_norm(x)
            h = modulate(normalized, m[3], m[4], observed).astype(mx.bfloat16)
            h = self.linear(base + f".{side}_mlp.out_proj", self.gelu(self.linear(base + f".{side}_mlp.in_proj", h)))
            outputs.append(materialize(gated_add(x, h, m[5], observed)))
        del joined, part, h
        return outputs

    def final(self, image, vec, grid, shape):
        chunk_size = 512
        shift, scale = mx.split(self.linear("final_layer.adaLN_modulation.1", silu(vec), mx.bfloat16), 2, axis=-1)
        weights = {
            name: (self.store.get(name + ".weight"), self.store.get(name + ".bias"))
            for name in ("final_layer.patch_split", "final_layer.output_projection")
        }

        def project(name, value):
            w, b = weights[name]
            return materialize(value.astype(mx.float32) @ w.T + b)

        outputs = []
        for start in range(0, image.shape[1], chunk_size):
            part = image[:, start : start + chunk_size]
            delta = project("final_layer.patch_split", part).reshape(*part.shape[:2], 4, part.shape[-1])
            hidden = self.backend.layer_norm(part[:, :, None].astype(mx.float32) + delta)
            hidden = hidden * (1 + scale[:, None, None].astype(mx.float32)) + shift[:, None, None].astype(mx.float32)
            outputs.append(project("final_layer.output_projection", hidden))
        out = unfold_patches(mx.concatenate(outputs, axis=1), grid)
        # The source's unpatchify einsum is autocast to BF16, followed by
        # its wrapper's FP32 output conversion. Preserve that last rounding.
        return materialize(out[:, :, : shape[0], : shape[1], : shape[2]].astype(mx.bfloat16).astype(mx.float32))

    def __call__(
        self,
        latent,
        states,
        timestep,
        fps,
        glyph,
        text_mask,
        glyph_mask,
        *,
        condition,
        vision_states=None,
        observed_timestep=None,
        progress=None,
    ):
        image, grid = self.patch_embed(latent, condition)
        vec, text, mask = self.conditioning(states, text_mask, glyph, glyph_mask, timestep, vision_states)
        image, text = image.astype(text.dtype), text.astype(text.dtype)
        observed_mask = None
        block_times = vec
        if observed_timestep is not None:
            observed_vec = self.time_vector("condition_embedder.time_in", observed_timestep)
            block_times = mx.stack([vec, observed_vec])
            observed_mask = (mx.arange(image.shape[1]) < grid[1] * grid[2])[None, :, None]
        block_vec = materialize(self.linear("condition_embedder.block_projection", silu(block_times), mx.float32))
        rope = rope_table(grid, latent.shape[2:], self.config, fps)
        self.store.clear()
        self.adapter.clear()
        mx.clear_cache()
        previous_cache_limit = mx.set_cache_limit(1024 << 20)
        if previous_cache_limit < 1024 << 20:
            mx.set_cache_limit(previous_cache_limit)
        try:
            for i in range(self.config["mm_double_blocks_depth"]):
                prefix = f"double_blocks.{i}."
                self.store.prefetch(prefix)
                self.adapter.prefetch(prefix)
                image, text = self.block(i, image, text, block_vec, rope, mask, timestep, observed_mask)
                self.store.clear()
                self.adapter.clear()
                if progress:
                    progress("transformer", i + 1, self.config["mm_double_blocks_depth"])
        finally:
            # Weights stay per-layer; only unused allocations are reused.
            # Restore the caller's budget even if a block fails.
            self.store.clear()
            self.adapter.clear()
            mx.clear_cache()
            mx.set_cache_limit(previous_cache_limit)
        result = self.final(image, vec, grid, latent.shape[2:])
        self.store.clear()
        self.adapter.clear()
        mx.clear_cache()
        return result
