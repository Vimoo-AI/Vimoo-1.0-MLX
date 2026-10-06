"""Text- or image-conditioned generation with the distilled Lite model."""

from copy import deepcopy
import hashlib
import time

from .config import ModelError, write_json
from .generation import GenerationConfig
from .loaders import ModelBundle
from .noise import initial_latents
from .sampling import EulerScheduler, reference_anchor


_NOISE_SEED_UNSET = object()


class VimooPipeline:
    @classmethod
    def from_pretrained(cls, model):
        return cls(ModelBundle(model))

    def __init__(self, bundle):
        self.bundle = bundle

    def __call__(
        self,
        prompt,
        reference_image=None,
        output=None,
        *,
        progress=None,
        latents=None,
        noise_seed=_NOISE_SEED_UNSET,
        sol=False,
        **overrides,
    ):
        started = time.monotonic()
        import mlx.core as mx
        import numpy as np

        from .backend import Backend
        from .image_processing import cover_crop, load_reference_image, reference_output_size, vision_pixels
        from .models.encoders import ByT5Encoder, QwenEncoder
        from .models.transformer import VimooTransformer
        from .models.vae import WanVAE
        from .models.vae_encoder import WanImageEncoder
        from .models.vision import SiglipVisionEncoder
        from .video import check_output, export_mp4

        if output is not None:
            output, _ = check_output(output)

        if not isinstance(prompt, str):
            raise ModelError("prompt must be a string")
        if not isinstance(sol, bool):
            raise ModelError("sol must be a boolean")
        bundle = self.bundle
        observed = reference_image is not None
        if observed:
            reference_image = load_reference_image(reference_image)
            # Bound automatic sizing to 720p while retaining the image ratio.
            # Explicit dimensions take precedence over the automatic size.
            width, height = reference_output_size(reference_image)
            overrides.setdefault("height", height)
            overrides.setdefault("width", width)
        if noise_seed is not _NOISE_SEED_UNSET:
            if "initial_noise_seed" in overrides:
                raise ModelError("provide noise_seed or the recipe's initial_noise_seed once")
            overrides["initial_noise_seed"] = noise_seed
        request = GenerationConfig.resolve(bundle.recipe, "i2v" if observed else "t2v", overrides)
        config = request.values
        height, width, num_frames, fps = (config[name] for name in ("height", "width", "num_frames", "fps"))
        scheduler = EulerScheduler(config["custom_timesteps"], bundle.scheduler_config["num_train_timesteps"])
        shape = (1, bundle.components["vae"]["z_dim"], (num_frames - 1) // 4 + 1, height // 16, width // 16)
        # Validate caller input and prepare CPU noise before any model encoding.
        with mx.stream(mx.cpu):
            latent = initial_latents(shape, config["initial_noise_seed"], latents)
            noise_sha256 = hashlib.sha256(np.asarray(latent.view(mx.uint16)).tobytes()).hexdigest()
        backend = Backend()
        stages, stage_peaks = {}, {}
        step_seconds = []

        def release(*names):
            for name in names:
                bundle.stores[name].clear()
            mx.clear_cache()

        def finish_stage(name, begin):
            mx.synchronize()
            stages[name] = time.monotonic() - begin
            stage_peaks[name] = mx.get_peak_memory()
            mx.reset_peak_memory()

        with mx.stream(backend.device):
            mx.reset_peak_memory()
            begin = time.monotonic()
            qwen = QwenEncoder(
                bundle.stores["text_encoder"],
                bundle.components["text_encoder"],
                bundle.directories["tokenizer"],
                backend,
            )
            text, text_mask = qwen(prompt, progress)
            mx.eval(text, text_mask)
            del qwen
            release("text_encoder")
            # The reference runs the glyph encoder in FP32 on CPU.
            with mx.stream(mx.cpu):
                byt5 = ByT5Encoder(
                    bundle.stores["text_encoder_2"],
                    bundle.components["text_encoder_2"],
                    bundle.directories["tokenizer_2"],
                    Backend("cpu"),
                )
                glyph, glyph_mask = byt5(prompt, progress)
                mx.eval(glyph, glyph_mask)
            del byt5
            release("text_encoder_2")
            cond = {
                "positive": text.astype(mx.bfloat16),
                "positive_mask": text_mask.astype(mx.bool_),
                "glyph": glyph.astype(mx.bfloat16),
                "glyph_mask": glyph_mask.astype(mx.bool_),
            }
            mx.eval(cond)
            finish_stage("text", begin)
            vision, reference = None, None
            if observed:
                begin = time.monotonic()
                image = cover_crop(reference_image, height, width, integer_center=False)
                pixels = mx.array(vision_pixels(image, bundle.components["image_processor"]))
                vision = SiglipVisionEncoder(
                    bundle.stores["vision_encoder"], bundle.components["vision_encoder"], backend
                )(pixels, progress).astype(mx.bfloat16)
                mx.eval(vision)
                release("vision_encoder")
                image = cover_crop(reference_image, height, width)
                pixels = mx.array(
                    ((np.asarray(image, np.float32) / np.float32(255) - np.float32(0.5)) / np.float32(0.5))[None]
                ).astype(mx.bfloat16)
                encoder = WanImageEncoder(bundle.stores["vae"], bundle.components["vae"], backend=backend)
                reference = encoder.encode(pixels, progress=progress)
                mx.eval(reference)
                del encoder
                release("vae")
                finish_stage("image", begin)
            condition = mx.zeros((1, shape[1] + 1, *shape[2:]), mx.bfloat16)
            anchor = None
            if observed:
                condition[:, : shape[1], :1] = reference
                condition[:, shape[1] :, :1] = 1
                anchor = reference_anchor(reference, latent[:, :, :1], config["i2v_anchor_tau"])
                latent = mx.concatenate([anchor, latent[:, :, 1:]], axis=2)
            transformer = VimooTransformer(
                bundle.stores["transformer"],
                bundle.components["transformer"],
                backend,
                bundle.adapter,
                bundle.adapter_scale,
                sol=sol,
            )
            begin = time.monotonic()
            if progress:
                progress("step", 0, len(scheduler.timesteps))
            for i, timestep in enumerate(scheduler.timesteps):
                step_started = time.monotonic()
                flow = transformer(
                    latent,
                    cond["positive"],
                    float(timestep),
                    fps,
                    cond["glyph"],
                    cond["positive_mask"],
                    cond["glyph_mask"],
                    condition=condition,
                    vision_states=vision,
                    observed_timestep=config["i2v_anchor_tau"] * bundle.scheduler_config["num_train_timesteps"]
                    if observed
                    else None,
                    progress=progress,
                )
                if observed:
                    flow = mx.concatenate([mx.zeros_like(flow[:, :, :1]), flow[:, :, 1:]], axis=2)
                latent = scheduler.step(flow, latent)
                if observed:
                    latent = mx.concatenate([anchor, latent[:, :, 1:]], axis=2)
                mx.eval(latent)
                step_seconds.append(time.monotonic() - step_started)
                if progress:
                    progress("step", i + 1, len(scheduler.timesteps))
            if observed:
                latent = mx.concatenate([reference, latent[:, :, 1:]], axis=2)
                mx.eval(latent)
            finish_stage("denoise", begin)
            del transformer, cond, condition, flow, vision, reference, anchor
            bundle.adapter.clear()
            release("transformer")
            begin = time.monotonic()
            decoder = WanVAE(bundle.stores["vae"], bundle.components["vae"], backend=backend)
            result = decoder.decode(latent, progress)
            vae_block_size = decoder.convolution_block_size
            mx.eval(result)
            finish_stage("decode", begin)
            del decoder
            release("vae")
            if output is not None:
                begin = time.monotonic()
                if progress:
                    progress("export", 0, 1)
                export_mp4(result, output, fps)
                if progress:
                    progress("export", 1, 1)
                finish_stage("export", begin)
            metadata = {
                "model": "Vimoo Lite TI2V Distilled",
                "task": "i2v" if observed else "t2v",
                "height": height,
                "width": width,
                "num_frames": num_frames,
                "fps": fps,
                "steps": len(scheduler.timesteps),
                "sampling": request.metadata(),
                "executed_timesteps": scheduler.timesteps.tolist(),
                "sampler_seed": config["seed"],
                "sampler_seed_used": False,  # Lite Euler has no per-step random draws.
                "noise_seed": config["initial_noise_seed"] if latents is None else None,
                "initial_noise": {
                    "source": "cpu_channel_first" if latents is None else "caller_latents",
                    "shape": list(shape),
                    "layout": "BCFHW",
                    "dtype": "bfloat16",
                    "sha256": noise_sha256,
                },
                "model_identity": deepcopy(bundle.identities),
                "attention": {"mode": "sol", "tau": -0.412, "dense_first_step_and_block0": True}
                if sol
                else {"mode": "dense"},
                "vae_decode_mode": "causal_spatial_tiled",
                "vae_convolution_block_size": vae_block_size,
                "stages_seconds": stages,
                "steps_seconds": step_seconds,
                "stages_peak_bytes": stage_peaks,
                "model_load_seconds": bundle.load_seconds,
                "generation_seconds": time.monotonic() - started,
                "mlx_peak_bytes": max(stage_peaks.values()),
                "backend": backend.info(),
            }
            if output is not None:
                write_json(str(output) + ".json", metadata)
            return result, metadata
