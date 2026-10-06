"""Real payload binding, cache invalidation and complete loader coverage."""

from copy import deepcopy
import hashlib
import json

import pytest

from vimoo_mlx.bindings import verify_file
from vimoo_mlx.config import ModelError, read_json
from vimoo_mlx.loaders import ModelBundle, local_release


def test_current_public_binding_loads_without_noise_asset(release, monkeypatch):
    import huggingface_hub

    root, _, _ = release
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("all components are local"))
    bundle = ModelBundle(root)
    assert len(bundle.adapter.entries) == 2
    assert bundle.adapter_scale == 0.5
    assert set(bundle.stores) == {"transformer", "vae", "text_encoder", "text_encoder_2", "vision_encoder"}
    assert all(v["verification"] == "sha256" for v in bundle.identities["files"].values())
    assert not (root / "assets/noise_121f.pt").exists()


@pytest.mark.parametrize(
    "relative",
    [
        "transformer/config.json",
        "transformer/base.safetensors",
        "lora/lite_ti2v_distilled/pytorch_lora_weights.safetensors",
    ],
)
def test_wrong_payload_rejected_before_shared_download(release, relative, monkeypatch):
    import huggingface_hub

    root, _, _ = release
    path = root / relative
    data = path.read_bytes()
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("invalid package fetched shared files")
    )
    with pytest.raises(ModelError, match="SHA-256 differs"):
        ModelBundle(root)


def test_missing_binding_and_wrong_adapter_targets(release):
    root, index, recipe = release
    broken = deepcopy(recipe)
    del broken["base"]["files"]["transformer/base.safetensors"]
    with pytest.raises(ModelError, match="exactly"):
        local_release(root, index, broken)
    path = root / "lora/lite_ti2v_distilled/adapter_config.json"
    config = read_json(path)
    config["target_modules"] = ["wrong"]
    path.write_text(json.dumps(config))
    with pytest.raises(ModelError, match="target does not match"):
        local_release(root, index, recipe)


def test_payload_identity_cache_invalidates_on_write_and_symlink(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    first = tmp_path / "first"
    payload = bytes(2 << 20)
    first.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    link = tmp_path / "weight"
    link.symlink_to(first)
    assert verify_file(link, digest)["verification"] == "sha256"
    assert verify_file(link, digest)["verification"] == "identity_cache"
    with first.open("r+b") as stream:
        stream.write(b"x")
    with pytest.raises(ModelError, match="SHA-256 differs"):
        verify_file(link, digest)
    second = tmp_path / "second"
    second.write_bytes(payload)
    link.unlink()
    link.symlink_to(second)
    assert verify_file(link, digest)["verification"] == "sha256"


def test_json_duplicate_keys_rejected(tmp_path):
    path = tmp_path / "recipe.json"
    path.write_text('{"seed": 0, "seed": 1234}')
    with pytest.raises(ModelError, match="duplicate JSON key"):
        read_json(path)


@pytest.mark.parametrize("field,value", [("use_rslora", True), ("use_dora", True), ("alpha_pattern", {"layer": 32})])
def test_unsupported_adapter_scaling_is_rejected(release, field, value):
    root, index, recipe = release
    path = root / "lora/lite_ti2v_distilled/adapter_config.json"
    config = read_json(path)
    config[field] = value
    path.write_text(json.dumps(config))
    with pytest.raises(ModelError, match="unsupported adapter"):
        local_release(root, index, recipe)


@pytest.mark.parametrize("name,value", [("model_id", "Vimoo-1.0-I2V-Distilled"), ("task", "i2v")])
def test_wrong_task_or_model_fails_before_binding_and_download(release, name, value):
    root, _, recipe = release
    recipe[name] = value
    (root / "lora/lite_ti2v_distilled/recipe.json").write_text(json.dumps(recipe))
    with pytest.raises(ModelError, match="unsupported " + name):
        ModelBundle(root)
