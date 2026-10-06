# Third-party notices

Vimoo-1.0-MLX

This Python implementation is distributed under Apache-2.0. Model weights,
tokenizers and image processors are external assets with their own licenses.
The code distribution does not include those assets.

The Transformer patch layout, text-conditioning sequence and rotary embedding
helpers retain adaptations of hunyuan_video15_{dit,text,rope,linear}.zig from
the MIT-licensed Vimoo MLX implementation, Copyright (c) 2026 David. Its license
is reproduced in THIRD_PARTY_LICENSES/MLX_SERVE_MIT.txt.

The current TI2V arithmetic, flow sampling and Wan VAE use Hugging Face
Diffusers as their reference. Copyright 2025 The Wan Team and The HuggingFace
Team. Original code is Apache-2.0; see LICENSE.
https://github.com/huggingface/diffusers

Apple MLX supplies the CPU and Metal array operators. MLX is MIT licensed,
Copyright Apple Inc.; see THIRD_PARTY_LICENSES/MLX_MIT.txt. No dependency is
patched during inference.

Numerical rounding, normalization and CPU BF16 normal sampling follow PyTorch's
reference algorithms (ATen MT19937RNGEngine, TransformationHelper and CPU
DistributionTemplates).
PyTorch is BSD licensed; see THIRD_PARTY_LICENSES/PYTORCH_BSD.txt.
Image resizing uses Pillow. Rescaling and normalization follow the Hugging Face
Transformers 4.57.1 SigLIP processor. Transformers is Apache-2.0 licensed.

The inference package imports neither PyTorch, Transformers nor Diffusers.

Sol attention adapts the native Vimoo MLX kernels and helpers, based on
yshenaw/ComfyUI-SolAttn-MPS, Copyright (c) 2026 yshenaw. The MIT license and
upstream attribution are in THIRD_PARTY_LICENSES/SOL_ATTN_MIT.txt and
THIRD_PARTY_LICENSES/SOL_ATTN_NOTICE.txt. MLX Steel helpers are supplied by
the pinned installed MLX package.
