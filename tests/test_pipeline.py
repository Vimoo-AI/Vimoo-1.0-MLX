"""CPU cached-conditioning diagnostics through the real pipeline call boundary.

These tests replace model encoders/denoiser/decoder with small deterministic
components. They validate sampling and lifecycle, not Metal video quality.
"""

from copy import deepcopy
from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from vimoo_mlx.config import ModelError
from vimoo_mlx.pipeline import VimooPipeline


@pytest.fixture
def diagnostic(monkeypatch, recipe):
    import mlx.core as mx

    from vimoo_mlx.backend import Backend
    import vimoo_mlx.backend as backend
    import vimoo_mlx.image_processing as images
    import vimoo_mlx.models.encoders as encoders
    import vimoo_mlx.models.transformer as transformers
    import vimoo_mlx.models.vae as vae
    import vimoo_mlx.models.vae_encoder as image_encoder
    import vimoo_mlx.models.vision as vision

    calls = {"text": [], "trajectory": [], "image": [], "sol": []}
    for task in ("t2v", "i2v"):
        recipe["recipes"][task].update(height=32, width=32, num_frames=9)
    recipe["recipes"]["i2v"]["initial_noise_seed"] = 5678
    monkeypatch.setattr(backend, "Backend", lambda kind="gpu": Backend("cpu"))
    # Linux has no Metal memory counters. These diagnostics do not report peaks.
    monkeypatch.setattr(mx, "reset_peak_memory", lambda: None)
    monkeypatch.setattr(mx, "get_peak_memory", lambda: 0)
    monkeypatch.setattr(mx, "clear_cache", lambda: None)

    class Store:
        def clear(self):
            pass

    class Text:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, prompt, progress):
            calls["text"].append(prompt)
            return mx.ones((1, 1, 1)), mx.ones((1, 1), mx.bool_)

    class Vision(Text):
        def __call__(self, pixels, progress):
            return mx.ones((1, 1, 1))

    class Image(Text):
        def encode(self, pixels, progress):
            return mx.full((1, 48, 1, pixels.shape[1] // 16, pixels.shape[2] // 16), 1.0078125, mx.bfloat16)

    class Transformer(Text):
        def __init__(self, *args, sol=False, **kwargs):
            calls["sol"].append(sol)

        def __call__(self, latent, text, timestep, fps, *args, **kwargs):
            calls["trajectory"].append(np.asarray(latent.view(mx.uint16)).copy())
            calls["image"].append(kwargs["observed_timestep"])
            return mx.full(latent.shape, timestep / 997 + fps / 100, mx.float32)

    class Decoder(Text):
        convolution_block_size = 96

        def decode(self, latent, progress):
            return mx.array(latent)

    monkeypatch.setattr(encoders, "QwenEncoder", Text)
    monkeypatch.setattr(encoders, "ByT5Encoder", Text)
    monkeypatch.setattr(vision, "SiglipVisionEncoder", Vision)
    monkeypatch.setattr(image_encoder, "WanImageEncoder", Image)
    monkeypatch.setattr(transformers, "VimooTransformer", Transformer)
    monkeypatch.setattr(vae, "WanVAE", Decoder)
    monkeypatch.setattr(images, "cover_crop", lambda image, height, width, **k: np.zeros((height, width, 3), np.uint8))
    monkeypatch.setattr(images, "vision_pixels", lambda *a: np.zeros((1, 2, 2, 3), np.float32))
    names = ("vae", "transformer", "text_encoder", "text_encoder_2", "vision_encoder", "image_processor")
    bundle = SimpleNamespace(
        recipe=recipe,
        scheduler_config={"num_train_timesteps": 1000},
        stores={name: Store() for name in names},
        components={name: {} for name in names},
        directories={"tokenizer": None, "tokenizer_2": None},
        adapter=Store(),
        adapter_scale=0.5,
        identities={"model_id": recipe["model_id"]},
        load_seconds=0,
    )
    bundle.components["vae"]["z_dim"] = 48
    return VimooPipeline(bundle), calls, recipe


@pytest.mark.parametrize("task", ["t2v", "i2v"])
def test_default_and_explicit_recipe_full_twelve_step_trajectory(diagnostic, task):
    import mlx.core as mx

    pipe, calls, recipe = diagnostic
    image = Image.new("RGB", (32, 32)) if task == "i2v" else None
    with mx.stream(mx.cpu):
        first, metadata = pipe("cached prompt", image)
        first_trajectory = calls["trajectory"][:]
        calls["trajectory"].clear()
        explicit_config = deepcopy(recipe["recipes"][task])
        explicit_config.update(width=metadata["width"], height=metadata["height"])
        second, explicit_metadata = pipe("cached prompt", image, **explicit_config)
        assert bool(mx.array_equal(first, second))
        assert len(first_trajectory) == 12
        assert all(np.array_equal(a, b) for a, b in zip(first_trajectory, calls["trajectory"]))
        assert metadata["sampling"] == explicit_metadata["sampling"]
        assert metadata["noise_seed"] == recipe["recipes"][task]["initial_noise_seed"]
        assert metadata["vae_convolution_block_size"] == 96
        if task == "i2v":
            # The denoiser observes the noisy anchor on every step; the decoder
            # receives the clean reference, which can differ after BF16 rounding.
            anchor = first_trajectory[0][:, :, :1]
            assert all(np.array_equal(x[:, :, :1], anchor) for x in first_trajectory)
            assert bool(mx.all(first[:, :, :1] == 1.0078125))
            assert calls["image"] == [1.0] * 24


@pytest.mark.parametrize("task", ["t2v", "i2v"])
def test_sol_opt_in_metadata_and_repeated_call_isolation(diagnostic, task, tmp_path, monkeypatch):
    import mlx.core as mx
    import vimoo_mlx.video as video

    monkeypatch.setattr(video, "check_output", lambda output: (output, None))
    monkeypatch.setattr(video, "export_mp4", lambda *args: None)
    pipe, calls, _ = diagnostic
    image = Image.new("RGB", (32, 32)) if task == "i2v" else None
    with mx.stream(mx.cpu):
        for index, (options, attention) in enumerate(
            [
                ({}, {"mode": "dense"}),
                ({"sol": True}, {"mode": "sol", "tau": -0.412, "dense_first_step_and_block0": True}),
                ({}, {"mode": "dense"}),
                ({"sol": False}, {"mode": "dense"}),
            ]
        ):
            output = tmp_path / f"{index}.mp4"
            _, metadata = pipe("cached", image, output=output, **options)
            assert metadata["attention"] == attention
            assert json.loads(output.with_suffix(".mp4.json").read_text())["attention"] == attention
            assert "sol" not in metadata["sampling"]
    assert calls["sol"] == [False, True, False, False]


@pytest.mark.parametrize("sol", [None, "false", 0, 1])
def test_invalid_sol_fails_before_encoding(diagnostic, sol):
    pipe, calls, _ = diagnostic
    with pytest.raises(ModelError, match="sol must be a boolean"):
        pipe("cached", sol=sol)
    assert calls["text"] == []
    assert calls["sol"] == []


def test_repeated_calls_task_switch_and_zero_seed_isolation(diagnostic):
    import mlx.core as mx

    pipe, calls, _ = diagnostic
    with mx.stream(mx.cpu):
        first, metadata = pipe("cached")
        pipe("cached", Image.new("RGB", (32, 32)), noise_seed=0, i2v_first_frame_replace=False, guidance_rescale=0)
        second, repeated = pipe("cached")
        changed, changed_metadata = pipe("cached", noise_seed=0)
        assert bool(mx.array_equal(first, second))
        assert not bool(mx.array_equal(first, changed))
        assert repeated["sampling"] == metadata["sampling"]
        sampler_changed, independent = pipe("cached", seed=0)
        assert bool(mx.array_equal(first, sampler_changed))
        assert independent["sampler_seed"] == 0
        assert independent["noise_seed"] == 1234
        assert independent["sampler_seed_used"] is False
        assert changed_metadata["noise_seed"] == 0
        assert calls["image"][:12] == [None] * 12
        assert calls["image"][12:24] == [1.0] * 12


def test_caller_latents_priority_and_clean_i2v_endpoint(diagnostic, monkeypatch):
    import mlx.core as mx
    import vimoo_mlx.noise as noise

    def fail(*args):
        pytest.fail("RNG called despite caller latents")

    monkeypatch.setattr(noise, "cpu_noise_bits", fail)
    pipe, calls, _ = diagnostic
    with mx.stream(mx.cpu):
        caller = mx.full((1, 48, 3, 2, 2), -3.25, mx.bfloat16)
        result, metadata = pipe("cached", Image.new("RGB", (32, 32)), latents=caller, noise_seed=0, width=32, height=32)
        assert bool(mx.all(caller == -3.25))
        assert metadata["noise_seed"] is None
        assert metadata["initial_noise"]["source"] == "caller_latents"
        assert np.all(calls["trajectory"][0][:, :, :1] == 0x3F80)  # noisy anchor = 1.0
        assert bool(mx.all(result[:, :, :1] == 1.0078125))


def test_invalid_config_and_latents_fail_before_encoding(diagnostic):
    import mlx.core as mx

    pipe, calls, _ = diagnostic
    with mx.stream(mx.cpu):
        with pytest.raises(ModelError, match="guidance_scale"):
            pipe("cached", guidance_scale=2)
        with pytest.raises(ModelError, match="BF16"):
            pipe("cached", latents=mx.zeros((1,), mx.float32))
        with pytest.raises(ModelError, match="initial_noise_seed"):
            pipe("cached", noise_seed=None)
        with pytest.raises(ModelError, match="once"):
            pipe("cached", noise_seed=0, initial_noise_seed=1234)
        assert calls["text"] == []


@pytest.mark.parametrize(
    "size, expected",
    [
        ((49, 65), (832, 1104)),
        ((65, 49), (1104, 832)),
        ((64, 48), (1104, 816)),
        ((7, 9), (832, 1088)),
        ((3840, 2160), (1280, 720)),
        ((2160, 3840), (720, 1280)),
    ],
)
@pytest.mark.parametrize("as_path", [False, True])
def test_image_dimensions_drive_output_and_do_not_leak_to_next_call(diagnostic, tmp_path, size, expected, as_path):
    import mlx.core as mx

    pipe, _, recipe = diagnostic
    original_recipe = deepcopy(recipe)
    image = Image.new("RGB", size)
    if as_path:
        path = tmp_path / "reference.png"
        image.save(path)
        image = path
    width, height = expected
    with mx.stream(mx.cpu):
        result, metadata = pipe("cached", image)
        assert result.shape == (1, 48, 3, height // 16, width // 16)
        assert metadata["sampling"]["width"] == width
        assert metadata["sampling"]["height"] == height
        _, following = pipe("cached")
        assert following["sampling"]["width"] == 32
        assert following["sampling"]["height"] == 32
    assert recipe == original_recipe


@pytest.mark.parametrize(
    "overrides", [{"width": 32}, {"height": 32}, {"width": 32, "height": 32}, {"width": 1920, "height": 1088}]
)
def test_explicit_dimensions_override_only_the_requested_image_dimensions(diagnostic, overrides):
    import mlx.core as mx

    pipe, _, _ = diagnostic
    with mx.stream(mx.cpu):
        result, metadata = pipe("cached", Image.new("RGB", (49, 65)), **overrides)
    width, height = overrides.get("width", 832), overrides.get("height", 1104)
    assert result.shape == (1, 48, 3, height // 16, width // 16)
    assert metadata["sampling"]["width"] == width
    assert metadata["sampling"]["height"] == height


def test_invalid_image_request_fails_before_encoding(diagnostic, tmp_path):
    pipe, calls, _ = diagnostic
    with pytest.raises(ModelError, match="multiples of sixteen"):
        pipe("cached", Image.new("RGB", (49, 65)), width=33)
    with pytest.raises(ModelError, match="local image path or PIL image"):
        pipe("cached", object())
    with pytest.raises(FileNotFoundError):
        pipe("cached", tmp_path / "missing.png")
    assert calls["text"] == []


def test_image_orientation_drives_output_dimensions(diagnostic, tmp_path):
    import mlx.core as mx

    pipe, _, _ = diagnostic
    image = Image.new("RGB", (49, 65))
    image.getexif()[274] = 6
    path = tmp_path / "rotated.png"
    image.save(path, exif=image.getexif())
    with mx.stream(mx.cpu):
        result, metadata = pipe("cached", path)
    assert metadata["width"] == 1104
    assert metadata["height"] == 832
    assert result.shape == (1, 48, 3, 52, 69)


@pytest.mark.parametrize("sol", [False, True])
def test_cli_passes_sol_and_preserves_recipe_noise(tmp_path, monkeypatch, sol):
    from vimoo_mlx.cli import main
    import vimoo_mlx.video as video

    monkeypatch.setattr(video, "check_output", lambda output: (output, None))
    requests = []

    class Pipe:
        def __call__(self, *args, **kwargs):
            requests.append(kwargs)

    monkeypatch.setattr(VimooPipeline, "from_pretrained", lambda model: Pipe())
    argv = ["--model", "local", "--prompt", "hello", "--output", str(tmp_path / "test.mp4")]
    if sol:
        argv.append("--sol")
    assert main(argv) == 0
    assert "noise_seed" not in requests[-1]
    assert requests[-1]["sol"] is sol


@pytest.mark.parametrize("options", [{}, {"width": 640}, {"height": 480}, {"width": 1920, "height": 1088}])
@pytest.mark.parametrize("image", [None, "reference.png"])
def test_cli_passes_only_explicit_output_dimensions(tmp_path, monkeypatch, options, image):
    from vimoo_mlx.cli import main
    import vimoo_mlx.video as video

    monkeypatch.setattr(video, "check_output", lambda output: (output, None))
    requests = []

    class Pipe:
        def __call__(self, *args, **kwargs):
            requests.append(kwargs)

    monkeypatch.setattr(VimooPipeline, "from_pretrained", lambda model: Pipe())
    argv = ["--model", "local", "--prompt", "hello", "--output", str(tmp_path / "test.mp4")]
    if image:
        argv.extend(["--image", image])
    for name, value in options.items():
        argv.extend(["--" + name, str(value)])
    assert main(argv) == 0
    assert requests[0]["reference_image"] == image
    assert {name: requests[0][name] for name in ("width", "height") if name in requests[0]} == options


@pytest.mark.parametrize("option", ["--width", "--height"])
@pytest.mark.parametrize("value", ["0", "-16", "33", "1.5", "invalid"])
def test_cli_rejects_invalid_dimensions_before_loading(monkeypatch, option, value):
    from vimoo_mlx.cli import main

    def fail(model):
        pytest.fail("model loaded for an invalid CLI request")

    monkeypatch.setattr(VimooPipeline, "from_pretrained", fail)
    with pytest.raises(SystemExit) as error:
        main(["--model", "local", "--prompt", "hello", "--output", "video.mp4", option, value])
    assert error.value.code == 2


@pytest.mark.parametrize("task", ["t2v", "i2v"])
def test_cli_and_python_execute_equivalent_generation_requests(diagnostic, tmp_path, monkeypatch, task):
    import json
    import mlx.core as mx
    from vimoo_mlx.cli import main
    import vimoo_mlx.video as video

    pipe, _, _ = diagnostic
    monkeypatch.setattr(VimooPipeline, "from_pretrained", lambda model: pipe)
    monkeypatch.setattr(video, "check_output", lambda output: (output, None))
    monkeypatch.setattr(video, "export_mp4", lambda *args: None)
    output = tmp_path / "cli.mp4"
    options = dict(
        width=32,
        height=48,
        num_frames=5,
        fps=12.5,
    )
    argv = ["--model", "local", "--prompt", "cached", "--output", str(output)]
    image = None
    if task == "i2v":
        image = tmp_path / "reference.png"
        Image.new("RGB", (49, 65)).save(image)
        argv.extend(["--image", str(image)])
    for name, value in options.items():
        argv.append("--" + name.replace("_", "-"))
        if isinstance(value, list):
            argv.extend(str(x) for x in value)
        else:
            argv.append(str(value))
    with mx.stream(mx.cpu):
        _, expected = pipe("cached", reference_image=image, **options)
        assert main(argv) == 0
    actual = json.loads(Path(str(output) + ".json").read_text())
    for name in ("sampling", "initial_noise", "task", "noise_seed", "executed_timesteps"):
        assert actual[name] == expected[name]


@pytest.mark.parametrize(
    "option, value",
    [
        ("--num-frames", "1"),
        ("--num-frames", "4"),
        ("--fps", "0"),
        ("--fps", "nan"),
        ("--fps", "inf"),
    ],
)
def test_cli_rejects_invalid_generation_values_before_loading(monkeypatch, option, value):
    from vimoo_mlx.cli import main

    def fail(model):
        pytest.fail("model loaded for invalid CLI generation parameters")

    monkeypatch.setattr(VimooPipeline, "from_pretrained", fail)
    with pytest.raises(SystemExit) as error:
        main(["--model", "local", "--prompt", "hello", "--output", "video.mp4", option, value])
    assert error.value.code == 2


@pytest.mark.parametrize("option", ["--noise-seed", "--latents", "--custom-timesteps", "--num-inference-steps"])
def test_cli_does_not_expose_advanced_sampling_controls(monkeypatch, option):
    from vimoo_mlx.cli import main

    def fail(model):
        pytest.fail("model loaded for an unsupported CLI option")

    monkeypatch.setattr(VimooPipeline, "from_pretrained", fail)
    with pytest.raises(SystemExit) as error:
        main(["--model", "local", "--prompt", "hello", "--output", "video.mp4", option, "1"])
    assert error.value.code == 2
