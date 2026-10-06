"""Wan residual 48-channel VAE decoder with mixed precision and causal caches.

Explicit OITHW -> OTHWI convolution mapping. Output patch order and temporal
first-chunk behavior follow AutoencoderKLWan, including DupUp3D shortcuts.
"""

import mlx.core as mx
from ..backend import Backend
from .common import materialize, silu


def synchronize(x):
    # Retire command-buffer references before the next layer allocates.
    mx.eval(x)
    mx.synchronize()
    return x


def write_slice(output, index, value):
    # Retire the old output before the next slice update so MLX can reuse it.
    output[index] = value
    mx.eval(output)
    mx.synchronize()


def denormalize_latents(latent, config):
    # Inverse std is formed in FP32, THEN BF16;
    # division and addition retain the incoming scheduler-state dtype.
    mean = mx.array(config["latents_mean"], dtype=mx.bfloat16)[None, :, None, None, None]
    inverse_std = (1 / mx.array(config["latents_std"], dtype=mx.float32)).astype(mx.bfloat16)[None, :, None, None, None]
    return latent / inverse_std + mean


def add_dup_up(upsampled, original, factor_t, first_chunk):
    """Broadcast the model's DupUp3D shortcut without repeating video buffers."""
    b, t, h, w, ci = original.shape
    co = upsampled.shape[-1]
    ratio = ci // co
    split = []
    for size in (factor_t, 2, 2):
        count = min(size, ratio)
        split.append(count)
        ratio //= count
    ct, ch, cw = split
    view = original.reshape(b, t, h, w, co, ct, ch, cw).transpose(0, 1, 5, 2, 6, 3, 7, 4)
    output_t = 1 if first_chunk and factor_t > 1 else factor_t
    if output_t == 1 and ct > 1:
        view = view[:, :, -1:]
    expected = (b, t * output_t, h * 2, w * 2, co)
    expanded = upsampled.reshape(b, t, output_t, h, 2, w, 2, co)
    return materialize(expanded + view).reshape(expected)


def unpatchify(x):
    # Wan uses (width-patch,height-patch) order in its stored 12 channels.
    b, t, h, w, c = x.shape
    x = x.transpose(0, 4, 1, 2, 3).reshape(b, c // 4, 2, 2, t, h, w)
    return x.transpose(0, 1, 4, 5, 3, 6, 2).reshape(b, c // 4, t, h * 2, w * 2)


@mx.compile
def metal_norm_silu(x, gamma):
    part = x.astype(mx.float32)
    norm = mx.maximum(mx.sqrt(mx.sum(mx.square(part), axis=-1, keepdims=True)), 1e-12)
    return silu(part / norm * (x.shape[-1] ** 0.5) * gamma).astype(mx.bfloat16)


class WanVAE:
    def __init__(self, store, config, *, backend=None):
        self.backend = backend or Backend()
        self.store, self.config = store, config
        self.cache = {}
        self.filters = {}
        self.convolution_block_size = 96

    def filter(self, name):
        if name not in self.filters:
            weight = self.store.conv(name + ".weight").astype(mx.bfloat16)
            bias = self.store.get(name + ".bias").astype(mx.bfloat16)
            mx.eval(weight, bias)
            self.filters[name] = weight, bias
            self.store.clear()
        return self.filters[name]

    def cache_feature(self, x):
        # The only consumers are BF16-autocast convolutions. Round at cache
        # storage instead of keeping FP32 SiLU features until the next call;
        # no normalization or other arithmetic reads these cached values.
        x = x.astype(mx.bfloat16)
        # A BF16 temporal slice can otherwise retain its full parent buffer.
        # mx.array(array) owns a compact copy, including for contiguous views.
        return materialize(mx.array(x))

    def convolve(self, x, weight, bias, padding=0, stride=1):
        pads = (padding,) * (x.ndim - 2)
        return self.convolve_tiles([x], weight, bias, pads, pads, stride)

    def convolve_tiles(self, parts, weight, bias, before, after, stride=1, norm_gamma=None):
        """Tile each convolution's output, retaining the exact input halo.

        This bounds convolution workspaces, rather than decoding independent
        image tiles. Temporal history and spatial normalization stay shared.
        """
        x = parts[-1]
        if all(size == 1 for size in weight.shape[1:-1]) and not any((*before, *after)):
            value = synchronize(self.backend.mixed_conv(x, weight, bias, mx.bfloat16, stride=stride))
            self.store.clear()
            return value
        kh, kw = weight.shape[-3:-1]
        height, width = x.shape[-3:-1]
        oh, ow = (
            (size + a + b - kernel) // stride + 1
            for size, a, b, kernel in zip((height, width), before[-2:], after[-2:], (kh, kw))
        )
        output = None
        block = self.convolution_block_size
        for top in range(0, oh, block):
            bottom = min(top + block, oh)
            for left in range(0, ow, block):
                right = min(left + block, ow)
                start_h, end_h = top * stride - before[-2], (bottom - 1) * stride + kh - before[-2]
                start_w, end_w = left * stride - before[-1], (right - 1) * stride + kw - before[-1]
                index = (
                    ...,
                    slice(max(0, start_h), min(height, end_h)),
                    slice(max(0, start_w), min(width, end_w)),
                    slice(None),
                )
                crops = [part[index] for part in parts]
                if norm_gamma is not None:
                    crops[-1] = metal_norm_silu(crops[-1], norm_gamma)
                crop = mx.concatenate(crops, axis=1) if len(crops) > 1 else crops[0]
                pads = [(0, 0)]
                if weight.ndim == 5:
                    pads.append((before[0], after[0]))
                pads += [
                    (max(0, -start_h), max(0, end_h - height)),
                    (max(0, -start_w), max(0, end_w - width)),
                    (0, 0),
                ]
                crop = mx.pad(crop, pads)
                value = materialize(self.backend.mixed_conv(crop, weight, bias, mx.bfloat16, stride=stride))
                if output is None:
                    shape = (*value.shape[:-3], oh, ow, value.shape[-1])
                    output = mx.zeros(shape, value.dtype)
                write_slice(output, (..., slice(top, bottom), slice(left, right), slice(None)), value)
                del crop, crops, value
        self.store.clear()
        return output

    def conv(self, name, x, cached=True):
        weight, bias = self.filter(name)
        if weight.ndim == 4:
            batch, time, height, width, channels = x.shape
            out = self.convolve(x.reshape(batch * time, height, width, channels), weight, bias, weight.shape[1] // 2)
            return synchronize(out.reshape(batch, time, *out.shape[1:]))
        temporal, kh, kw = weight.shape[1:4]
        padding = temporal - 1
        previous = None
        if cached and temporal > 1:
            previous = self.cache.get(name)
            tail = x[:, -2:]
            if tail.shape[1] < 2 and previous is not None:
                tail = mx.concatenate([previous[:, -1:], tail], axis=1)
            self.cache[name] = self.cache_feature(tail)
            if previous is not None:
                padding -= previous.shape[1]
        parts = [x] if previous is None else [previous, x]
        return self.convolve_tiles(parts, weight, bias, (padding, kh // 2, kw // 2), (0, kh // 2, kw // 2))

    def norm(self, name, x):
        x = x.astype(mx.float32)
        gamma = self.store.get(name + ".gamma").reshape(-1)
        # F.normalize(..., eps=1e-12) * sqrt(channels), not RMSNorm eps=1e-6.
        norm = mx.maximum(self.backend.channel_norm(x), 1e-12)
        return synchronize(x / norm * (x.shape[-1] ** 0.5) * gamma)

    def norm_silu(self, x, gamma, output=None):
        # Normalization reduces channels only. Spatial tiles retain its FP32
        # arithmetic and round at the following convolution's BF16 boundary.
        output = mx.zeros(x.shape, mx.bfloat16) if output is None else output
        for top in range(0, x.shape[-3], 64):
            for left in range(0, x.shape[-2], 64):
                index = (..., slice(top, top + 64), slice(left, left + 64), slice(None))
                value = metal_norm_silu(x[index], gamma)
                write_slice(output, index, value)
                del value
        return output

    def conv_norm_silu(self, name, norm_name, x):
        weight, bias = self.filter(name)
        gamma = self.store.get(norm_name + ".gamma").reshape(-1)
        previous = self.cache.get(name)
        parts = [x] if previous is None else [previous, x]
        kt, kh, kw = weight.shape[1:4]
        before = (kt - 1 - (previous.shape[1] if previous is not None else 0), kh // 2, kw // 2)
        y = self.convolve_tiles(
            parts,
            weight,
            bias,
            before,
            (0, kh // 2, kw // 2),
            norm_gamma=gamma,
        )
        del parts
        # Once convolution reads have retired, reuse a complete two-frame
        # cache allocation rather than retaining both old and new history.
        tail = x[:, -2:]
        reusable = previous if previous is not None and previous.shape == tail.shape and tail.shape[1] == 2 else None
        self.cache.pop(name, None)
        tail = self.norm_silu(tail, gamma, output=reusable)
        if tail.shape[1] < 2 and previous is not None:
            tail = mx.concatenate([previous[:, -1:], tail], axis=1)
        self.cache[name] = materialize(tail)
        return y

    def spatial_attention(self, name, x):
        b, t, h, w, c = x.shape
        qkv = self.conv(name + ".to_qkv", self.norm(name + ".norm", x))
        q, k, v = [z.reshape(b * t, h * w, 1, c).transpose(0, 2, 1, 3) for z in mx.split(qkv, 3, axis=-1)]
        y = self.backend.attention(q, k, v).transpose(0, 2, 1, 3).reshape(b, t, h, w, c)
        return synchronize(x + self.conv(name + ".proj", y))

    def upsample(self, name, x, temporal, first_chunk):
        if temporal and not first_chunk:
            key = name + ".time_conv"
            batch, time, height, width, channels = x.shape
            previous = self.cache.get(key)
            tail = x[:, -2:]
            if tail.shape[1] < 2:
                last = mx.zeros_like(tail) if previous is None else previous[:, -1:]
                tail = mx.concatenate([last, tail], axis=1)
            weight, bias = self.filter(key)
            parts = [x] if previous is None else [previous, x]
            before = (2 if previous is None else 0, 0, 0)
            x = self.convolve_tiles(parts, weight, bias, before, (0, 0, 0))
            self.cache[key] = self.cache_feature(tail)
            x = x.reshape(batch, time, height, width, 2, channels).transpose(0, 1, 4, 2, 3, 5)
            x = x.reshape(batch, time * 2, height, width, channels)
        return self.spatial_upsample(name, x)

    def spatial_upsample(self, name, x):
        batch, time, height, width, channels = x.shape
        frames = x.reshape(batch * time, height, width, channels)
        key = name + ".resample.1"
        weight, bias = self.filter(key)
        output = None
        for i in range(batch * time):
            expanded = mx.repeat(mx.repeat(frames[i : i + 1], 2, axis=1), 2, axis=2)
            value = materialize(self.convolve(expanded, weight, bias, weight.shape[1] // 2))
            if output is None:
                output = mx.zeros((batch * time, *value.shape[1:]), value.dtype)
            write_slice(output, slice(i, i + 1), value)
            del expanded, value
        return synchronize(output.reshape(batch, time, *output.shape[1:]))

    def decode_chunk(self, x, first):
        state = [self.conv("decoder.conv_in", x)]
        del x
        self.consume_resnet("decoder.mid_block.resnets.0", state)
        state.append(self.spatial_attention("decoder.mid_block.attentions.0", state.pop()))
        self.consume_resnet("decoder.mid_block.resnets.1", state)
        temporal = list(reversed(self.config["temperal_downsample"]))
        levels = len(self.config["dim_mult"])
        for i in range(levels):
            p = f"decoder.up_blocks.{i}"
            original = state[0] if i < levels - 1 else None
            for j in range(self.config["num_res_blocks"] + 1):
                self.consume_resnet(p + f".resnets.{j}", state)
            if i < levels - 1:
                state.append(self.upsample(p + ".upsampler", state.pop(), temporal[i], first))
                state.append(add_dup_up(state.pop(), original, 2 if temporal[i] else 1, first))
            del original
            synchronize(state[0])
        return self.conv_norm_silu("decoder.conv_out", "decoder.norm_out", state.pop())

    def consume_resnet(self, name, state):
        """Transfer ownership so projected inputs die after their last use."""
        x = state.pop()
        residual = (
            self.conv(name + ".conv_shortcut", x, cached=False)
            if name + ".conv_shortcut.weight" in self.store.entries
            else x
        )
        y = self.conv_norm_silu(name + ".conv1", name + ".norm1", x)
        # conv1 has been materialized; its causal cache owns a compact copy.
        # When there is no shortcut projection, residual correctly retains x.
        del x
        state.append(synchronize(residual + self.conv_norm_silu(name + ".conv2", name + ".norm2", y)))

    def decode(self, latent, progress=None):
        self.cache = {}
        previous_cache_limit = mx.set_cache_limit(128 << 20)
        if previous_cache_limit < 128 << 20:
            mx.set_cache_limit(previous_cache_limit)
        try:
            x = denormalize_latents(latent, self.config)
            x = x.astype(mx.float32).transpose(0, 2, 3, 4, 1)
            x = self.conv("post_quant_conv", x, cached=False)
            chunks = []
            for i in range(x.shape[1]):
                y = self.decode_chunk(x[:, i : i + 1], first=i == 0)
                chunks.append(materialize(mx.clip(unpatchify(y), -1, 1)))
                if progress:
                    progress("vae", i + 1, x.shape[1])
            del x, y
            self.cache.clear()
            self.filters.clear()
            self.store.clear()
            mx.clear_cache()
            return materialize(mx.concatenate(chunks, axis=2).astype(mx.float32))
        finally:
            self.cache.clear()
            self.filters.clear()
            self.store.clear()
            mx.clear_cache()
            mx.set_cache_limit(previous_cache_limit)
