"""Bounded RGB transfer and ffmpeg export; no framework dependency."""

from pathlib import Path
import shutil
import subprocess

import mlx.core as mx
import numpy as np

from .config import ModelError


def check_output(output):
    output = Path(output)
    for path in (output, Path(str(output) + ".json")):
        if path.exists():
            raise ModelError(f"refusing to overwrite {path}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ModelError("video export requires ffmpeg on PATH")
    return output, ffmpeg


def export_mp4(video, output, fps):
    output, ffmpeg = check_output(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    b, c, frames, height, width = video.shape
    if b != 1 or c != 3:
        raise ModelError("video export requires [1,3,F,H,W]")
    command = [
        ffmpeg,
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        try:
            for i in range(frames):
                pixels = mx.clip((video[0, :, i].transpose(1, 2, 0).astype(mx.float32) + 1) / 2, 0, 1)
                pixels = mx.round(pixels * 255).astype(mx.uint8)
                process.stdin.write(np.asarray(pixels).tobytes())
            process.stdin.close()
            error = process.stderr.read().decode()
            if process.wait():
                raise ModelError(f"ffmpeg failed: {error}")
        except BaseException:
            process.kill()
            process.wait()
            raise
