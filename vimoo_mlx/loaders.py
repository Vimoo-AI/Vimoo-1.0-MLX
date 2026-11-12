"""Load distilled Lite directly from its native Diffusers components and LoRA."""

from pathlib import Path
import time

from .bindings import file_digest, verify_file
from .config import ModelError, read_json, require, safe_path
from .generation import GenerationConfig
from .sampling import EulerScheduler
from .tensors import TensorStore

COMPONENT_CLASSES = {
    "transformer": "VimooTransformer3DModel",
    "vae": "AutoencoderKLWan",
    "text_encoder": "Qwen2_5_VLTextModel",
    "text_encoder_2": "T5EncoderModel",
    "vision_encoder": "SiglipVisionModel",
    "tokenizer": "Qwen2TokenizerFast",
    "tokenizer_2": "ByT5Tokenizer",
    "image_processor": "SiglipImageProcessor",
}

SHARED_FILES = {
    "vae": ["vae/*"],
    "text_encoder": ["config.json", "*.safetensors", "*.safetensors.index.json"],
    "vision_encoder": ["config.json", "model.safetensors"],
    "tokenizer": ["tokenizer*", "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json"],
    "image_processor": ["preprocessor_config.json"],
}


def distilled_recipe(root, index):
    """Read the Lite package's distilled recipe and validate its scheduler."""
    require(
        index,
        _class_name="VimooModularPipeline",
        _vimoo_task="ti2v",
        _vimoo_sampling_profile="lite_ti2v_anchor",
        _vimoo_distilled_sampling_profile="lite_ti2v_distilled",
        _vimoo_distilled_conditioning_profile="lite_compact",
    )
    recipe = read_json(Path(root) / "lora/lite_ti2v_distilled/recipe.json")
    require(
        recipe,
        format="vimoo-release-recipe-v1",
        model_id="Vimoo-1.0-Lite-TI2V-Distilled",
        task="ti2v",
        sampling_profile="lite_ti2v_distilled",
    )
    _, cls, info = index["scheduler_distilled"]
    if cls != "VimooTI2VFlowMatchEulerDiscreteScheduler":
        raise ModelError(f"unsupported scheduler_distilled: {cls}")
    require(info, pretrained_model_name_or_path=".")
    config = read_json(safe_path(root, info["subfolder"]) / "scheduler_config.json")
    require(config, _class_name=cls, num_train_timesteps=1000, shift=12.0)
    for task in ("t2v", "i2v"):
        request = GenerationConfig.resolve(recipe, task, {})
        EulerScheduler(request.values["custom_timesteps"], config["num_train_timesteps"])
    return recipe


def local_release(root, index, recipe):
    """Check local base/adapter identity before resolving shared components."""
    try:
        require(recipe["base"], component="transformer")
        require(index["transformer"][2], pretrained_model_name_or_path=".", subfolder="transformer")
        bindings = recipe["base"]["files"]
        if not isinstance(bindings, dict):
            raise ModelError("base.files must be a public file binding object")
        prefix = "transformer/"
        index_name = prefix + "diffusion_pytorch_model.safetensors.index.json"
        small_files = {prefix + "config.json", index_name}
        if not small_files <= bindings.keys():
            raise ModelError("base.files must bind the transformer config and weight index")
        verified = {name: verify_file(safe_path(root, name), bindings[name]) for name in sorted(small_files)}
        weight_map = read_json(safe_path(root, index_name))["weight_map"]
        if not isinstance(weight_map, dict) or not weight_map:
            raise ModelError("transformer weight_map must be a nonempty object")
        shards = set(weight_map.values())
        if any(not isinstance(name, str) or "/" in name or not name.endswith(".safetensors") for name in shards):
            raise ModelError("transformer index must reference local safetensors shards")
        required = small_files | {prefix + name for name in shards}
        if set(bindings) != required:
            raise ModelError("base.files must bind exactly the config, index and indexed weight shards")
        for name in sorted(required - small_files):
            verified[name] = verify_file(safe_path(root, name), bindings[name])
        base = TensorStore(root / "transformer")
        config = read_json(root / "transformer/config.json")
        require(
            config,
            _class_name="VimooTransformer3DModel",
            numerical_profile="lite",
            precision_policy="fp32_io_time",
            patch_size=[1, 2, 2],
            patch_architecture="hidden_merge_split",
            hidden_size=3072,
            heads_num=24,
            in_channels=48,
            out_channels=48,
            mm_double_blocks_depth=40,
            rope_dim_list=[16, 56, 56],
            sampling_profile="lite_ti2v_anchor",
        )
        info = recipe["adapter"]
        require(
            info,
            path="lora/lite_ti2v_distilled",
            weight_name="pytorch_lora_weights.safetensors",
            storage_dtype="float32",
            compute_dtype="bfloat16",
            rank=128,
            alpha=64,
            effective_scale=0.5,
        )
        directory = safe_path(root, info["path"])
        weight = safe_path(directory, info["weight_name"])
        if set(directory.glob("*.safetensors")) != {weight}:
            raise ModelError("distilled adapter must contain exactly its bound weight file")
        verified[info["path"] + "/" + info["weight_name"]] = verify_file(weight, info["sha256"])
        adapter_config = read_json(directory / "adapter_config.json")
        require(
            adapter_config,
            peft_type="LORA",
            r=info["rank"],
            lora_alpha=info["alpha"],
            lora_dropout=0,
            bias="none",
            base_model_name_or_path="Vimoo-AI/Vimoo-1.0-Lite-MLX",
        )
        for name, supported in {
            "use_dora": False,
            "use_rslora": False,
            "fan_in_fan_out": False,
            "rank_pattern": {},
            "alpha_pattern": {},
        }.items():
            if adapter_config.get(name, supported) != supported:
                raise ModelError(f"unsupported adapter {name}: {adapter_config[name]!r}")
        targets = adapter_config["target_modules"]
        if not isinstance(targets, list) or not targets or any(not isinstance(t, str) for t in targets):
            raise ModelError("adapter target_modules must be a nonempty string list")
        if len(set(targets)) != len(targets):
            raise ModelError("duplicate adapter target_modules")
        adapter = TensorStore(directory)
        adapter.entries = {key.removeprefix("transformer."): value for key, value in adapter.entries.items()}
        expected = {}
        for target in targets:
            meta = base.schema.get(target + ".weight")
            if meta is None or len(meta["shape"]) != 2:
                raise ModelError(f"adapter target does not match the base: {target}")
            out_size, in_size = meta["shape"]
            expected[target + ".lora_A.weight"] = {"shape": [info["rank"], in_size], "dtype": "F32"}
            expected[target + ".lora_B.weight"] = {"shape": [out_size, info["rank"]], "dtype": "F32"}
        adapter.validate(expected)
        identities = {
            "model_id": recipe["model_id"],
            "sampling_profile": recipe["sampling_profile"],
            "conditioning_profile": index["_vimoo_distilled_conditioning_profile"],
            "files": verified,
            "recipe_sha256": file_digest(root / "lora/lite_ti2v_distilled/recipe.json"),
            "adapter_config_sha256": file_digest(directory / "adapter_config.json"),
            "model_index_sha256": file_digest(root / "modular_model_index.json"),
        }
        return base, adapter, config, identities
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        if isinstance(exc, ModelError):
            raise
        raise ModelError(f"invalid distilled base/adapter binding: {exc}") from exc


class ModelBundle:
    def __init__(self, model):
        try:
            self._load(model)
        except (KeyError, TypeError, IndexError, AttributeError) as exc:
            raise ModelError(f"invalid or incomplete distilled model package: {exc}") from exc

    def _load(self, model):
        from huggingface_hub import snapshot_download

        started = time.monotonic()
        self.root = Path(model).expanduser()
        self.index = read_json(self.root / "modular_model_index.json")
        glyph_files = ("text_encoder_2/model.safetensors", "tokenizer_2/tokenizer_config.json")
        if any(not (self.root / name).is_file() for name in glyph_files):
            raise ModelError(
                "Download and convert the ByT5 encoder before loading this model. "
                "See README Download weights and run convert_byt5.py with --format diffusers."
            )
        self.recipe = distilled_recipe(self.root, self.index)
        base, self.adapter, config, self.identities = local_release(self.root, self.index, self.recipe)
        self.adapter_scale = self.recipe["adapter"]["effective_scale"]
        _, _, scheduler_info = self.index["scheduler_distilled"]
        self.scheduler_config = read_json(safe_path(self.root, scheduler_info["subfolder"]) / "scheduler_config.json")
        self.identities["scheduler_sha256"] = file_digest(
            safe_path(self.root, scheduler_info["subfolder"]) / "scheduler_config.json"
        )
        for name, cls in COMPONENT_CLASSES.items():
            _, actual_class, info = self.index[name]
            if actual_class != cls:
                raise ModelError(f"unsupported {name}: {actual_class}")
            source = info["pretrained_model_name_or_path"]
            if source != "." and (not isinstance(info.get("revision"), str) or len(info["revision"]) != 40):
                raise ModelError(f"{name} must have a pinned component revision")
            if info["subfolder"]:
                safe_path(self.root, info["subfolder"])
        self.identities["components"] = {name: self.index[name][2].copy() for name in COMPONENT_CLASSES}
        self.directories, self.components, self.stores = {}, {"transformer": config}, {"transformer": base}
        for name in COMPONENT_CLASSES:
            _, _, info = self.index[name]
            source = info["pretrained_model_name_or_path"]
            subfolder = info["subfolder"]
            if source == ".":
                directory = safe_path(self.root, subfolder)
            else:
                snapshot = Path(snapshot_download(source, revision=info["revision"], allow_patterns=SHARED_FILES[name]))
                directory = safe_path(snapshot, subfolder) if subfolder else snapshot
            self.directories[name] = directory
            if name == "transformer":
                continue
            config_name = (
                "preprocessor_config.json"
                if name == "image_processor"
                else "tokenizer_config.json"
                if name.startswith("tokenizer")
                else "config.json"
            )
            config = read_json(directory / config_name)
            if name == "vision_encoder":
                config = {
                    "hidden_act": "gelu_pytorch_tanh",
                    "layer_norm_eps": 1e-6,
                    "num_channels": 3,
                    **config["vision_config"],
                }
            self.components[name] = config
            if name in ("tokenizer", "tokenizer_2", "image_processor"):
                continue
            store = TensorStore(directory)
            if name == "text_encoder":
                store.entries = {
                    k.removeprefix("model."): v for k, v in store.entries.items() if k.startswith("model.")
                }
            self.stores[name] = store

        self.load_seconds = time.monotonic() - started
