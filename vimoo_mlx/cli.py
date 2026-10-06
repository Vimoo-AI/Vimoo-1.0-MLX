"""Generate a video with the distilled Lite model."""

import argparse
import math
import sys
import time


def positive_integer(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def frame_count(value):
    number = positive_integer(value)
    if number <= 1 or (number - 1) % 4:
        raise argparse.ArgumentTypeError("num_frames must be 4n + 1 and greater than one")
    return number


def positive_fps(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("fps must be a finite positive number")
    return number


def output_dimension(value):
    dimension = int(value)
    if dimension <= 0 or dimension % 16:
        raise argparse.ArgumentTypeError("output dimensions must be positive multiples of 16")
    return dimension


def main(argv=None):
    parser = argparse.ArgumentParser(prog="vimoo-mlx", description="Vimoo Lite TI2V Distilled")
    parser.add_argument("--model", required=True, help="local Vimoo-1.0-Lite-MLX directory")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", help="reference image for image-to-video")
    parser.add_argument("--output", required=True)
    parser.add_argument("--width", type=output_dimension, help="output width in pixels (positive multiple of 16)")
    parser.add_argument("--height", type=output_dimension, help="output height in pixels (positive multiple of 16)")
    parser.add_argument(
        "--num-frames", type=frame_count, help="output frames: 4n + 1, greater than 1 (default: recipe)"
    )
    parser.add_argument("--fps", type=positive_fps, help="output frame rate (default: recipe)")
    parser.add_argument("--sol", action="store_true", help="enable Sol sparse attention (default: dense attention)")
    args = parser.parse_args(argv)
    from .config import ModelError
    from .pipeline import VimooPipeline
    from .progress import TerminalProgress
    from .video import check_output

    try:
        check_output(args.output)
        started = time.monotonic()
        with TerminalProgress() as progress:
            progress.status("Loading model...")
            pipeline = VimooPipeline.from_pretrained(args.model)
            overrides = {
                name: value
                for name, value in (
                    ("width", args.width),
                    ("height", args.height),
                    ("num_frames", args.num_frames),
                    ("fps", args.fps),
                )
                if value is not None
            }
            pipeline(
                args.prompt,
                reference_image=args.image,
                output=args.output,
                progress=progress,
                sol=args.sol,
                **overrides,
            )
    except (ModelError, FileNotFoundError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, f"{parser.prog}: interrupted\n")
    print(f"Saved {args.output} ({time.monotonic() - started:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
