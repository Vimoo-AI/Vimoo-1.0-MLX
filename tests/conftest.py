"""Small current-release fixtures; no model downloads or GPU required."""

from copy import deepcopy
import json

import pytest

GRID = [1000, 998.3, 996.5, 994.7, 991, 983.9, 973, 952.4, 923.1, 878, 800, 631.6]


@pytest.fixture
def recipe():
    common = {
        "height": 720,
        "width": 1280,
        "num_frames": 121,
        "fps": 24,
        "num_inference_steps": 12,
        "custom_timesteps": GRID,
        "timestep_space": "post_shift",
        "solver": "euler",
        "flow_shift": 12,
        "seed": 1234,
        "guidance_scale": 1,
        "guidance_rescale": 0,
        "negative_prompt": "",
        "initial_noise_mode": "cpu_channel_first",
        "initial_noise_seed": 1234,
    }
    return {
        "format": "vimoo-release-recipe-v1",
        "model_id": "Vimoo-1.0-Lite-TI2V-Distilled",
        "task": "ti2v",
        "sampling_profile": "lite_ti2v_distilled",
        "recipes": {
            "t2v": deepcopy(common),
            "i2v": {
                **deepcopy(common),
                "i2v_first_frame_replace": False,
                "i2v_anchor_tau": 0.001,
                "reference_guidance_scale": 1,
            },
        },
    }


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def release(tmp_path, recipe):
    import mlx.core as mx

    from vimoo_mlx.bindings import file_digest
    from vimoo_mlx.loaders import COMPONENT_CLASSES

    base = tmp_path / "transformer"
    adapter = tmp_path / "lora/lite_ti2v_distilled"
    base.mkdir()
    adapter.mkdir(parents=True)
    with mx.stream(mx.cpu):
        mx.save_safetensors(str(base / "base.safetensors"), {"layer.weight": mx.zeros((4, 3), mx.bfloat16)})
        mx.save_safetensors(
            str(adapter / "pytorch_lora_weights.safetensors"),
            {
                "transformer.layer.lora_A.weight": mx.zeros((128, 3), mx.float32),
                "transformer.layer.lora_B.weight": mx.zeros((4, 128), mx.float32),
            },
        )
    write_json(
        base / "config.json",
        {
            "_class_name": "VimooTransformer3DModel",
            "numerical_profile": "lite",
            "precision_policy": "fp32_io_time",
            "patch_size": [1, 2, 2],
            "patch_architecture": "hidden_merge_split",
            "hidden_size": 3072,
            "heads_num": 24,
            "in_channels": 48,
            "out_channels": 48,
            "mm_double_blocks_depth": 40,
            "rope_dim_list": [16, 56, 56],
            "sampling_profile": "lite_ti2v_anchor",
        },
    )
    write_json(
        base / "diffusion_pytorch_model.safetensors.index.json", {"weight_map": {"layer.weight": "base.safetensors"}}
    )
    write_json(
        adapter / "adapter_config.json",
        {
            "peft_type": "LORA",
            "r": 128,
            "lora_alpha": 64,
            "lora_dropout": 0,
            "bias": "none",
            "base_model_name_or_path": "Vimoo-AI/Vimoo-1.0-Lite-MLX",
            "target_modules": ["layer"],
        },
    )
    recipe["base"] = {
        "component": "transformer",
        "files": {"transformer/" + path.name: file_digest(path) for path in base.iterdir()},
    }
    recipe["adapter"] = {
        "path": "lora/lite_ti2v_distilled",
        "weight_name": "pytorch_lora_weights.safetensors",
        "sha256": file_digest(adapter / "pytorch_lora_weights.safetensors"),
        "rank": 128,
        "alpha": 64,
        "effective_scale": 0.5,
        "storage_dtype": "float32",
        "compute_dtype": "bfloat16",
    }
    write_json(adapter / "recipe.json", recipe)
    index = {
        "_class_name": "VimooModularPipeline",
        "_vimoo_task": "ti2v",
        "_vimoo_sampling_profile": "lite_ti2v_anchor",
        "_vimoo_distilled_sampling_profile": "lite_ti2v_distilled",
        "_vimoo_distilled_conditioning_profile": "lite_compact",
        **{
            name: ["diffusers", cls, {"pretrained_model_name_or_path": ".", "subfolder": name}]
            for name, cls in COMPONENT_CLASSES.items()
        },
        "scheduler_distilled": [
            "diffusers",
            "VimooTI2VFlowMatchEulerDiscreteScheduler",
            {"pretrained_model_name_or_path": ".", "subfolder": "scheduler_distilled"},
        ],
    }
    write_json(tmp_path / "modular_model_index.json", index)
    write_json(
        tmp_path / "scheduler_distilled/scheduler_config.json",
        {
            "_class_name": "VimooTI2VFlowMatchEulerDiscreteScheduler",
            "num_train_timesteps": 1000,
            "shift": 12,
        },
    )
    for name in COMPONENT_CLASSES.keys() - {"transformer"}:
        directory = tmp_path / name
        config_name = (
            "preprocessor_config.json"
            if name == "image_processor"
            else ("tokenizer_config.json" if name.startswith("tokenizer") else "config.json")
        )
        write_json(directory / config_name, {"vision_config": {}} if name == "vision_encoder" else {})
        if not name.startswith("tokenizer") and name != "image_processor":
            with mx.stream(mx.cpu):
                mx.save_safetensors(str(directory / "model.safetensors"), {"model.weight": mx.zeros((1,), mx.float32)})
    return tmp_path, index, recipe
