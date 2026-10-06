"""Resolve one independent generation request against the selected release recipe."""

from copy import deepcopy
from dataclasses import dataclass
import math

from .config import ModelError, require

COMMON_FIELDS = (
    "height",
    "width",
    "num_frames",
    "fps",
    "num_inference_steps",
    "custom_timesteps",
    "timestep_space",
    "solver",
    "flow_shift",
    "seed",
    "guidance_scale",
    "guidance_rescale",
    "negative_prompt",
    "initial_noise_mode",
    "initial_noise_seed",
)
IMAGE_DEFAULTS = {"i2v_first_frame_replace": False, "i2v_anchor_tau": 0.001, "reference_guidance_scale": 1}


@dataclass(frozen=True)
class GenerationConfig:
    task: str
    values: dict

    @classmethod
    def resolve(cls, recipe, task, overrides):
        try:
            selected = recipe["recipes"][task]
            if not isinstance(selected, dict):
                raise ModelError(f"missing {task} recipe")
            # The package's text token budget does not govern full-prompt encoding.
            selected = {name: value for name, value in selected.items() if name != "max_sequence_length"}
            required = COMMON_FIELDS + (tuple(IMAGE_DEFAULTS) if task == "i2v" else ())
            missing = set(required) - selected.keys()
            if missing:
                raise ModelError(f"{task} recipe is missing: {sorted(missing)}")
            allowed = set(COMMON_FIELDS) | IMAGE_DEFAULTS.keys()
            unknown = (overrides.keys() | selected.keys()) - allowed
            if unknown:
                raise ModelError(f"unsupported generation parameters: {sorted(unknown)}")
            values = deepcopy({**IMAGE_DEFAULTS, **selected, **overrides})
            cls._validate(values)
            values["custom_timesteps"] = tuple(values["custom_timesteps"])
            return cls(task, values)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ModelError(f"invalid or missing {task} recipe: {exc}") from exc

    @staticmethod
    def _validate(values):
        require(
            values,
            timestep_space="post_shift",
            solver="euler",
            flow_shift=12,
            guidance_scale=1,
            guidance_rescale=0,
            negative_prompt="",
            initial_noise_mode="cpu_channel_first",
            i2v_first_frame_replace=False,
            i2v_anchor_tau=0.001,
            reference_guidance_scale=1,
        )
        for name in ("flow_shift", "guidance_scale", "guidance_rescale", "i2v_anchor_tau", "reference_guidance_scale"):
            if type(values[name]) not in (int, float):
                raise ModelError(f"{name} must be numeric")
        if type(values["i2v_first_frame_replace"]) is not bool:
            raise ModelError("i2v_first_frame_replace must be a boolean")
        for name in ("height", "width", "num_frames", "num_inference_steps"):
            if type(values[name]) is not int or values[name] <= 0:
                raise ModelError(f"{name} must be a positive integer")
        if values["height"] % 16 or values["width"] % 16:
            raise ModelError("height and width must be multiples of sixteen")
        if values["num_frames"] <= 1 or (values["num_frames"] - 1) % 4:
            raise ModelError("num_frames must be 4n + 1 and greater than one")
        for name in ("seed", "initial_noise_seed"):
            if type(values[name]) is not int or not 0 <= values[name] < 2**64:
                raise ModelError(f"{name} must be an integer in [0, 2**64)")
        if type(values["fps"]) not in (int, float) or not math.isfinite(values["fps"]) or values["fps"] <= 0:
            raise ModelError("fps must be a finite positive number")
        grid = values["custom_timesteps"]
        if not isinstance(grid, (list, tuple)) or len(grid) != values["num_inference_steps"]:
            raise ModelError("custom_timesteps must match num_inference_steps")
        if any(type(t) not in (int, float) or not math.isfinite(t) or not 0 < t <= 1000 for t in grid):
            raise ModelError("custom_timesteps must contain finite values in (0, 1000]")
        if grid[0] != 1000:
            raise ModelError("the Lite Distilled recipe requires the first timestep to be 1000")
        if any(a <= b for a, b in zip(grid, grid[1:])):
            raise ModelError("custom_timesteps must be strictly descending")

    def metadata(self):
        result = deepcopy(self.values)
        result["custom_timesteps"] = list(result["custom_timesteps"])
        return result
