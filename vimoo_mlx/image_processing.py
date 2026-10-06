"""Reference image preprocessing without a Torch/Transformers runtime dependency."""

from math import sqrt
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from .config import ModelError


def load_reference_image(image):
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return ImageOps.exif_transpose(opened).convert("RGB")
    if not isinstance(image, Image.Image):
        raise ModelError("reference_image must be a local image path or PIL image")
    return ImageOps.exif_transpose(image).convert("RGB")


def reference_output_size(image):
    """Fit the oriented image ratio to a 720p pixel budget, aligned to 16."""
    pixel_budget = 1280 * 720
    scale = sqrt(pixel_budget / (image.width * image.height))
    # Clamp extreme aspect ratios as well: the other axis is at least 16.
    max_dimension = pixel_budget // 16
    width = min(max_dimension, max(16, int(image.width * scale) // 16 * 16))
    height = min(max_dimension, max(16, int(image.height * scale) // 16 * 16))
    return width, height


def cover_crop(image, height, width, *, integer_center=True):
    image = load_reference_image(image)
    if image.size == (width, height):
        return image.copy()
    ratio = max(width / image.width, height / image.height)
    image = image.resize((round(image.width * ratio), round(image.height * ratio)), Image.Resampling.LANCZOS)
    left, top = (image.width - width) / 2, (image.height - height) / 2
    if integer_center:
        left, top = round(left), round(top)
    return image.crop((left, top, left + width, top + height))


def validate_processor(config):
    size = config.get("size", {})
    if (
        config.get("do_resize") is not True
        or config.get("resample") != 3
        or config.get("do_rescale") is not True
        or config.get("do_normalize") is not True
    ):
        raise ModelError("TI2V requires explicit bicubic/rescale/normalize image processor")
    if not isinstance(size, dict) or not {"height", "width"} <= size.keys():
        raise ModelError("image processor requires explicit height and width")
    if any(type(size[k]) is not int or size[k] < 1 for k in ("height", "width")):
        raise ModelError("image processor dimensions must be positive integers")
    factor = config.get("rescale_factor")
    if type(factor) not in (int, float) or not np.isfinite(factor) or factor <= 0:
        raise ModelError("invalid image processor rescale factor")
    mean, std = np.asarray(config.get("image_mean"), np.float32), np.asarray(config.get("image_std"), np.float32)
    if (
        mean.shape != (3,)
        or std.shape != (3,)
        or not np.all(np.isfinite(mean))
        or not np.all(np.isfinite(std) & (std > 0))
    ):
        raise ModelError("invalid image processor normalization")


def vision_pixels(image, config):
    validate_processor(config)
    size = config["size"]
    image = image.resize((size["width"], size["height"]), Image.Resampling.BICUBIC)
    # SigLIP rescale uses FP64 multiplication before the FP32 normalization.
    pixels = (np.asarray(image).astype(np.float64) * config["rescale_factor"]).astype(np.float32)
    mean = np.asarray(config["image_mean"], np.float32)
    std = np.asarray(config["image_std"], np.float32)
    return ((pixels - mean) / std)[None]
