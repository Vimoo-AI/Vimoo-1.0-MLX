# <img src="assets/branding/vimoo-logo.svg" alt="Vimoo Logo" width="32" height="32" align="texttop"> Vimoo-1.0-MLX

[![Website](https://img.shields.io/badge/Website-Vimoo-181717?logo=google-chrome)](https://vimoo.ai)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-Vimoo--AI-orange?logo=huggingface)](https://huggingface.co/Vimoo-AI)
[![Vimoo-1.0](https://img.shields.io/badge/Vimoo--1.0-Repo-blue?logo=github)](https://github.com/Vimoo-AI/Vimoo-1.0)
[![ComfyUI-Vimoo](https://img.shields.io/badge/ComfyUI--Vimoo-Repo-blue?logo=github)](https://github.com/Vimoo-AI/ComfyUI-Vimoo)
[![Tech Report](https://img.shields.io/badge/Tech%20Report-Vimoo-red)](https://vimoo.ai/research)

Vimoo-1.0-MLX runs **Vimoo-1.0-Lite TI2V Distilled** on Apple Silicon, using the weights in **Vimoo-1.0-Lite-MLX**. One model generates a video from text or animates a reference image. It reads safetensors directly.

See the [Vimoo 1.0 repository](https://github.com/Vimoo-AI/Vimoo-1.0) for the model family, online API, system overview, architecture and evaluation.

## 🔥 News

- **[2026-10]** Release Vimoo 1.0: T2V / I2V models, Diffusers inference examples and ComfyUI workflows.

## 🎬 Showcase

https://github.com/user-attachments/assets/81a0aaf7-7f43-43d4-929e-dc73b36c9fef

## 🚀 Quick Start

### Installation

Use macOS 14 or newer on Apple Silicon, native arm64 Python 3.11 or newer,
and `ffmpeg` for MP4 output. The installation includes MLX 0.32.2.
Run these commands from this repository's directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
```

See the [MLX installation requirements](https://ml-explore.github.io/mlx/build/html/install.html).

### Download weights

Download [Vimoo-AI/Vimoo-1.0-Lite-MLX](https://huggingface.co/Vimoo-AI/Vimoo-1.0-Lite-MLX)
with its configuration files and distilled adapter:

```bash
hf download Vimoo-AI/Vimoo-1.0-Lite-MLX --local-dir ./models/Vimoo-1.0-Lite-MLX
```


#### ByT5 encoder

Vimoo uses [Glyph-SDXL-v2](https://huggingface.co/nlpcvcode/Glyph-SDXL-v2) as its ByT5 encoder. Download the encoder and the base ByT5 configuration and tokenizer, then convert the files for inference:

```bash
hf download nlpcvcode/Glyph-SDXL-v2 --revision a5aac7f492e85819208e7ed14aa4402d9c0b1b65 --include "checkpoints/byt5_model.pt" "assets/color_idx.json" "assets/multilingual_10-lang_idx.json" --local-dir ./glyph-source/Glyph-SDXL-v2
hf download google/byt5-small --revision 68377bdc18a2ffec8a0533fef03b1c513a4dd49d --include "config.json" "tokenizer_config.json" "special_tokens_map.json" --local-dir ./glyph-source/byt5-small
python3 -m venv .venv-glyph
.venv-glyph/bin/python -m pip install "torch>=2.6" "transformers==4.57.1" safetensors
.venv-glyph/bin/python tools/convert_byt5.py --source-dir ./glyph-source/Glyph-SDXL-v2 --base-dir ./glyph-source/byt5-small --output ./models/Vimoo-1.0-Lite-MLX --format diffusers
```

### Generate video

Replace the image with your own file:

```bash
vimoo-mlx --model ./models/Vimoo-1.0-Lite-MLX --prompt 'A young woman in a red coat walks through a snowy city street and looks up at the falling snow.' --output lite-t2v.mp4
vimoo-mlx --model ./models/Vimoo-1.0-Lite-MLX --prompt 'The dog shakes its whole body, then sits back down in the same spot. The camera remains fixed throughout.' --image dog.png --output lite-i2v.mp4
```

The image supplied with `--image` is used as the video's first frame.
Output width and height preserve the image aspect ratio at approximately
1280 × 720 total pixels, rounded down to multiples of 16 (minimum 16). Without an image, text-to-video defaults to
1280 × 720. Both tasks default to 121 frames at 24 fps using the model's
default twelve-step recipe.

The loader automatically selects the included distilled recipe, adapter and
scheduler. CLI options and Python keyword arguments override the recipe defaults for each call.

Transformer attention is dense by default. Add `--sol` to a CLI command or
pass `sol=True` in Python to enable Sol sparse attention. Sol approximates
attention and can change video details.

Shared components are downloaded at the revisions recorded in the model
directory. The loader fetches only the required files. Set `HF_HOME` to choose
the download cache; after downloading, `HF_HUB_OFFLINE=1` allows offline use.

## 🐍 Python API

```python
from vimoo_mlx import VimooPipeline

pipe = VimooPipeline.from_pretrained("./models/Vimoo-1.0-Lite-MLX")

# Text-to-video: generate a video from the prompt.
video, metadata = pipe("A young woman in a red coat walks through a snowy city street and looks up at the falling snow.", output="lite-t2v.mp4")

# Image-to-video: use the image as the first frame and infer the output size.
video, metadata = pipe(
    "The dog shakes its whole body, then sits back down in the same spot. The camera remains fixed throughout.",
    reference_image="dog.png",
    output="lite-i2v.mp4",
)
```

Use CLI options `--width` and `--height` (for example, `--width 640 --height 368`),
or pass `height` and `width` in Python to set the output size explicitly; each must be a
positive multiple of 16. With an image, each omitted dimension is inferred
from the image aspect ratio at approximately 720p total pixels. Explicit
sizes are not limited to this pixel budget. The image is resized proportionally and center-cropped as
needed to fit the output dimensions.

CLI and Python use the same generation settings:

| CLI option | Python argument | Default / accepted values |
| --- | --- | --- |
| `--width` / `--height` | `width` / `height` | Automatic sizing above; positive multiples of 16 |
| `--num-frames` | `num_frames` | `121`; greater than 1 and of the form `4n + 1` |
| `--fps` | `fps` | `24`; finite positive number |
| `--sol` | `sol` | Disabled; enables sparse attention |

For example, add `--num-frames 61 --fps 24` to a CLI command, or pass
`num_frames=61, fps=24` to `pipe(...)`.
Qwen text conditions use the full prompt token sequence without a fixed
length limit or padding.

Memory management is automatic. A JSON file beside each video records the
generation settings and timings.

## 📝 Prompting Guide

**Use English prompts.** The current open-source models have been validated only with English prompts. Generation quality and prompt adherence in other languages have not been validated. We recommend translating prompts into English before generation.

**Write clear, detailed prompts.** Specific descriptions of the subject, scene, action sequence, and camera movement can help produce results that better match your intent than short, vague prompts. See the [Prompt Guide](https://vimoo.ai/vimoo-docs/api#prompts) for structure and examples, and focus on relevant, consistent visual details.

The Prompt Guide describes automatic prompt enhancement in the hosted service. Local examples use your input prompt directly; follow the guide's writing structure and examples when preparing prompts.

## 🧪 Local Checks

Install development dependencies with `python3 -m pip install -e '.[dev]'`.

```bash
python3 -m pytest tests -q
ruff check vimoo_mlx tests
ruff format --check vimoo_mlx tests
```

## 📜 License

Vimoo-authored code in this repository is provided under the [Apache License 2.0](LICENSE).

- Commercial use, modification, and redistribution are permitted under the terms of the license.
- Redistribution must include a copy of the license, retain applicable copyright and attribution notices, and identify modified files.
- Attribution and third-party component notices are provided in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `THIRD_PARTY_LICENSES/`. Third-party components remain subject to their own licenses.
