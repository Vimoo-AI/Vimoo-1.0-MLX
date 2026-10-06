"""The Lite distilled recipe, fixed sampling and LoRA rounding."""

import json

import numpy as np
import pytest

from vimoo_mlx.config import ModelError
from vimoo_mlx.loaders import distilled_recipe
from vimoo_mlx.sampling import EulerScheduler, reference_anchor


def test_lite_package_selects_distilled_recipe(tmp_path, recipe):
    def write(relative, value):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    scheduler = {
        "_class_name": "VimooTI2VFlowMatchEulerDiscreteScheduler",
        "num_train_timesteps": 1000,
        "shift": 12.0,
    }
    index = {
        "_class_name": "VimooModularPipeline",
        "_vimoo_task": "ti2v",
        "_vimoo_sampling_profile": "lite_ti2v_anchor",
        "_vimoo_distilled_sampling_profile": "lite_ti2v_distilled",
        "_vimoo_distilled_conditioning_profile": "lite_compact",
        "scheduler_distilled": [
            "diffusers",
            scheduler["_class_name"],
            {"pretrained_model_name_or_path": ".", "subfolder": "scheduler_distilled"},
        ],
    }
    write("recipe.json", {"sampling_profile": "lite_ti2v_anchor", "adapter": None})
    write("scheduler/scheduler_config.json", {**scheduler, "shift": 8.0})
    write("scheduler_distilled/scheduler_config.json", scheduler)
    expected = recipe
    write("lora/lite_ti2v_distilled/recipe.json", expected)
    assert distilled_recipe(tmp_path, index) == expected
    write("scheduler_distilled/scheduler_config.json", {**scheduler, "shift": 8.0})
    with pytest.raises(ModelError, match="unsupported shift"):
        distilled_recipe(tmp_path, index)


def test_euler_and_anchor_keep_reference_rounding():
    import mlx.core as mx

    with mx.stream(mx.cpu):
        reference = mx.array([1.0078125], mx.bfloat16).reshape(1, 1, 1, 1, 1)
        noise = mx.array([-3.25], mx.bfloat16).reshape(reference.shape)
        anchor = reference_anchor(reference, noise, 0.001)
        expected = (
            reference.astype(mx.float32) * np.float32(0.999) + noise.astype(mx.float32) * np.float32(0.001)
        ).astype(mx.bfloat16)
        assert bool(mx.array_equal(anchor, expected))
        scheduler = EulerScheduler([1000, 998.3])
        sample = mx.array([1.0078125], mx.bfloat16)
        flow = mx.array([123.123], mx.float32)
        output = scheduler.step(flow, sample)
        expected = mx.array(np.asarray(sample.astype(mx.float32)) + np.asarray(flow) * np.float32(0.9983 - 1)).astype(
            mx.bfloat16
        )
        assert output.dtype == mx.bfloat16
        assert bool(mx.array_equal(output, expected))


def test_deferred_lora_adds_bias_after_bf16_delta():
    import mlx.core as mx

    from vimoo_mlx.backend import Backend
    from vimoo_mlx.models.common import Operations

    class Store:
        def __init__(self, values):
            self.entries = values

        def get(self, key):
            return self.entries[key]

    with mx.stream(mx.cpu):
        base = Store(
            {"layer.projection.weight": mx.array([[1]], mx.bfloat16), "layer.bias": mx.array([0.003], mx.float32)}
        )
        adapter = Store(
            {
                "layer.projection.lora_A.weight": mx.array([[1]], mx.float32),
                "layer.projection.lora_B.weight": mx.array([[0.008]], mx.float32),
            }
        )
        x = mx.array([[1]], mx.bfloat16)
        ops = Operations(base, Backend("cpu"), adapter=adapter)
        actual = ops.linear("layer", x, upcast_bias=True)
        expected = (x + mx.array([[0.008]], mx.bfloat16) * mx.array(0.5, mx.bfloat16)).astype(mx.float32) + 0.003
        assert actual.dtype == mx.float32
        assert bool(mx.array_equal(actual, expected))
        assert adapter.get("layer.projection.lora_A.weight").dtype == mx.float32
