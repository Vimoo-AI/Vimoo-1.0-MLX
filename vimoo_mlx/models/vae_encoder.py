"""Single-reference-frame Wan 2.2 encoder, sharing the native VAE operators."""

import mlx.core as mx

from .common import materialize
from .vae import WanVAE, synchronize
from ..config import ModelError


def average_shortcut(x, out_channels, temporal, spatial):
    b, t, h, w, c = x.shape
    pad = (-t) % temporal
    x = mx.pad(x, [(0, 0), (pad, 0), (0, 0), (0, 0), (0, 0)])
    t += pad
    x = x.reshape(b, t // temporal, temporal, h // spatial, spatial, w // spatial, spatial, c)
    x = x.transpose(0, 7, 2, 4, 6, 1, 3, 5)
    group = c * temporal * spatial * spatial // out_channels
    x = x.reshape(b, out_channels, group, t // temporal, h // spatial, w // spatial)
    return mx.mean(x.astype(mx.float32), axis=2).astype(x.dtype).transpose(0, 2, 3, 4, 1)


class WanImageEncoder(WanVAE):
    def encode(self, pixels, *, progress=None):
        previous_cache_limit = mx.set_cache_limit(128 << 20)
        if previous_cache_limit < 128 << 20:
            mx.set_cache_limit(previous_cache_limit)
        try:
            return self._encode(pixels, progress=progress)
        finally:
            self.cache.clear()
            self.filters.clear()
            self.store.clear()
            mx.clear_cache()
            mx.set_cache_limit(previous_cache_limit)

    def _encode(self, pixels, *, progress=None):
        """RGB in [-1,1], NHWC; return BCFHW posterior mode, never sample it."""
        if pixels.ndim != 4 or pixels.shape[0] != 1 or pixels.shape[-1] != 3:
            raise ModelError("VAE reference encoding requires one NHWC RGB image")
        self.cache.clear()
        b, h, w, c = pixels.shape
        if h % 16 or w % 16:
            raise ModelError("reference image dimensions must be multiples of 16")
        # Diffusers patchify orders width offset, height offset, then spatial axes.
        x = pixels.reshape(b, h // 2, 2, w // 2, 2, c).transpose(0, 1, 3, 5, 4, 2)
        x = x.reshape(b, 1, h // 2, w // 2, c * 4)
        x = self.conv("encoder.conv_in", x)
        levels = len(self.config["dim_mult"])
        for level in range(levels):
            p = f"encoder.down_blocks.{level}"
            original = x
            for block in range(self.config["num_res_blocks"]):
                state = [x]
                del x
                self.consume_resnet(p + f".resnets.{block}", state)
                x = state.pop()
            spatial = 2 if level < levels - 1 else 1
            temporal = 2 if level < levels - 1 and self.config["temperal_downsample"][level] else 1
            if spatial == 2:
                # The first image chunk bypasses temporal downsampling in WanResample.
                name = p + ".downsampler.resample.1"
                weight, bias = self.filter(name)
                value = mx.pad(x[:, 0], [(0, 0), (0, 1), (0, 1), (0, 0)])
                x = self.convolve(value, weight, bias, stride=2)
                x = x[:, None]
                synchronize(x)
            x = materialize(x + average_shortcut(original, x.shape[-1], temporal, spatial))
            del original
            if progress:
                progress("vae_encode", level + 1, levels)
        state = [x]
        del x
        self.consume_resnet("encoder.mid_block.resnets.0", state)
        state.append(self.spatial_attention("encoder.mid_block.attentions.0", state.pop()))
        self.consume_resnet("encoder.mid_block.resnets.1", state)
        x = self.conv_norm_silu("encoder.conv_out", "encoder.norm_out", state.pop())
        x = self.conv("quant_conv", x, cached=False)[..., : self.config["z_dim"]]
        latent = x.transpose(0, 4, 1, 2, 3)
        shape = (1, self.config["z_dim"], 1, 1, 1)
        mean = mx.array(self.config["latents_mean"], mx.bfloat16).reshape(shape)
        inverse = (1 / mx.array(self.config["latents_std"], mx.float32)).astype(mx.bfloat16).reshape(shape)
        latent = (latent.astype(mx.bfloat16) - mean) * inverse
        self.cache.clear()
        return materialize(latent)
