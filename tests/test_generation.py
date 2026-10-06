"""Request precedence, supported recipe boundaries and CPU noise identity."""

from copy import deepcopy
import hashlib

import numpy as np
import pytest

from vimoo_mlx.config import ModelError
from vimoo_mlx.generation import GenerationConfig
from vimoo_mlx.noise import cpu_noise_bits, initial_latents
from vimoo_mlx.sampling import EulerScheduler


@pytest.mark.parametrize("task", ["t2v", "i2v"])
def test_recipe_defaults_equal_explicit_request(recipe, task):
    default = GenerationConfig.resolve(recipe, task, {})
    explicit = GenerationConfig.resolve(recipe, task, recipe["recipes"][task])
    assert default == explicit
    zero = GenerationConfig.resolve(recipe, task, {"seed": 0, "guidance_rescale": 0, "i2v_first_frame_replace": False})
    assert zero.values["seed"] == 0
    assert zero.values["i2v_first_frame_replace"] is False
    assert recipe["recipes"][task]["seed"] == 1234
    zero.values["custom_timesteps"] = (1000,)
    assert len(default.values["custom_timesteps"]) == 12
    assert len(recipe["recipes"][task]["custom_timesteps"]) == 12


@pytest.mark.parametrize(
    "overrides",
    [
        {"solver": "heun"},
        {"timestep_space": "pre_shift"},
        {"guidance_scale": 2},
        {"reference_guidance_scale": 2},
        {"negative_prompt": "bad"},
        {"i2v_first_frame_replace": True},
        {"i2v_anchor_tau": 0},
        {"initial_noise_mode": "device"},
        {"flow_shift": 8},
        {"seed": False},
        {"initial_noise_seed": False},
        {"initial_noise_seed": -1},
        {"initial_noise_seed": 2**64},
        {"seed": -1},
        {"seed": 2**64},
        {"fps": float("nan")},
        {"width": 721},
        {"custom_timesteps": None},
        {"custom_timesteps": [1000] * 12},
        {"renoise_seed": 1001237},
    ],
)
def test_unsupported_request_fails(recipe, overrides):
    with pytest.raises(ModelError):
        GenerationConfig.resolve(recipe, "i2v", overrides)


def test_missing_recipe_never_uses_code_defaults(recipe):
    broken = deepcopy(recipe)
    del broken["recipes"]["i2v"]["i2v_anchor_tau"]
    with pytest.raises(ModelError, match="i2v_anchor_tau"):
        GenerationConfig.resolve(broken, "i2v", {})
    assert GenerationConfig.resolve(broken, "t2v", {}).values["seed"] == 1234
    with pytest.raises(ModelError, match="strictly descending after FP32"):
        EulerScheduler([1000, 1000 - 1e-9])


def test_cpu_noise_full_reference_identity():
    bits = cpu_noise_bits((1, 48, 31, 45, 80), 1234)
    assert bits.dtype == np.uint16
    assert (
        hashlib.sha256(bits.tobytes()).hexdigest() == "722946ed81cdd4bc4214bc5142b281cb832ab7fd42faf3af10ae265d3387f658"
    )


def test_noise_repeats_and_seed_changes():
    shape = (1, 48, 3, 2, 2)
    first = cpu_noise_bits(shape, 0)
    assert np.array_equal(first, cpu_noise_bits(shape, 0))
    assert not np.array_equal(first, cpu_noise_bits(shape, 1234))
    # The reference CPU MT19937 initialization uses the low 32 seed bits.
    assert np.array_equal(first, cpu_noise_bits(shape, 2**32))


def test_caller_latents_skip_rng_and_remain_unchanged(monkeypatch):
    import mlx.core as mx
    import vimoo_mlx.noise as noise

    def fail(*args):
        raise AssertionError("caller latents must bypass RNG")

    monkeypatch.setattr(noise, "cpu_noise_bits", fail)
    with mx.stream(mx.cpu):
        shape = (1, 48, 1, 1, 1)
        caller = mx.ones(shape, mx.bfloat16)
        result = initial_latents(shape, 0, caller)
        result[:, :, :1] = 2
        assert bool(mx.all(caller == 1))
        with pytest.raises(ModelError, match="BF16"):
            initial_latents(shape, 0, caller.astype(mx.float32))
        with pytest.raises(ModelError, match="finite"):
            initial_latents(shape, 0, mx.full(shape, float("inf"), mx.bfloat16))


def test_package_text_budget_is_not_an_effective_generation_limit(recipe):
    recipe["recipes"]["t2v"]["max_sequence_length"] = 1400
    resolved = GenerationConfig.resolve(recipe, "t2v", {})
    assert "max_sequence_length" not in resolved.metadata()
    assert recipe["recipes"]["t2v"]["max_sequence_length"] == 1400
    with pytest.raises(ModelError, match="unsupported generation parameters"):
        GenerationConfig.resolve(recipe, "t2v", {"max_sequence_length": 1400})
