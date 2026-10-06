"""Compact terminal progress; readable stage summaries when redirected."""

import os
import shutil
import sys
import time


_LABELS = {
    "qwen": "Encoding prompt",
    "byt5": "Encoding text in image",
    "vision": "Image features",
    "vae_encode": "Encoding reference",
    "vae": "Decoding video",
    "export": "Saving video",
}


def _duration(seconds):
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


class TerminalProgress:
    def __init__(self, stream=None, clock=None):
        self.stream = sys.stderr if stream is None else stream
        self.clock = time.monotonic if clock is None else clock
        self.terminal = self.stream.isatty() and os.environ.get("TERM") != "dumb"
        self.stage = None
        self.stage_started = None
        self.first_current = 0
        self.steps = 0
        self.completed_steps = 0
        self.sampling_started = None
        self.step_finished = None
        self.last_render = None
        self.visible = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.visible:
            self.stream.write("\r\x1b[2K")
            self.stream.flush()
            self.visible = False

    def status(self, message):
        if self.terminal:
            self._draw(message)
        else:
            self._log(message)

    def _log(self, message):
        self.stream.write(message + "\n")
        self.stream.flush()

    def _columns(self):
        try:
            return os.get_terminal_size(self.stream.fileno()).columns
        except (OSError, ValueError, AttributeError):
            return shutil.get_terminal_size().columns

    def _draw(self, message):
        # Clearing the line prevents stale characters and keeps errors readable.
        self.stream.write("\r\x1b[2K" + message[: max(0, self._columns() - 1)])
        self.stream.flush()
        self.visible = True

    def __call__(self, stage, current, total):
        now = self.clock()
        current = min(max(current, 0), total)
        sampling = stage in ("step", "transformer")
        if stage == "step":
            self.steps = total
            self.completed_steps = current
            if current == 0:
                self.sampling_started = now
            else:
                self.step_finished = now
        if sampling:
            label = "Generating"
            if self.sampling_started is None:
                self.sampling_started = now
            elapsed = now - self.sampling_started
            partial = current / total if stage == "transformer" else 0
            fraction = (self.completed_steps + partial) / self.steps if self.steps else 0
            active_step = min(self.steps, self.completed_steps + 1) if stage == "transformer" else current
            count = f"step {active_step}/{self.steps}" if self.steps else f"layer {current}/{total}"
            # Estimate only after a full step, excluding setup time. Subtract
            # time spent on the current step from the remaining sampling time.
            eta = None
            if self.completed_steps and self.step_finished is not None:
                average = (self.step_finished - self.sampling_started) / self.completed_steps
                eta = max(0, average * (self.steps - self.completed_steps) - (now - self.step_finished))
        else:
            label = _LABELS.get(stage, stage)
            if stage != self.stage:
                self.stage_started, self.first_current = now, current
            elapsed = now - self.stage_started
            fraction = current / total
            count = f"{current}/{total}"
            progressed = current - self.first_current
            eta = elapsed * (total - current) / progressed if progressed > 0 else None
        changed = stage != self.stage
        self.stage = stage
        if not self.terminal:
            # Layer completions recur on every denoising step. Log steps,
            # rather than duplicating both layer and step completion messages.
            if stage == "transformer":
                return
            if stage == "step" and current == 0:
                self._log(f"Generating {total} steps")
            elif current == total or stage == "step":
                self._log(f"{label} {count}  elapsed {_duration(elapsed)}")
            return
        if not changed and current != total and stage != "step" and self.last_render is not None:
            if now - self.last_render < 0.1:
                return
        self.last_render = now
        fraction = min(1, max(0, fraction))
        suffix = f" {fraction:4.0%}  {count}  elapsed {_duration(elapsed)}  ETA {_duration(eta) if eta is not None else '--:--'}"
        prefix = label + " "
        columns = self._columns()
        if len(prefix) + len(suffix) + 12 >= columns:
            suffix = (
                f" {fraction:.0%}  {count}  {_duration(elapsed)} / {_duration(eta) if eta is not None else '--:--'}"
            )
        width = max(0, min(24, columns - len(prefix) - len(suffix) - 3))
        filled = int(width * fraction)
        try:
            "━─".encode(getattr(self.stream, "encoding", None) or "utf-8")
            fill, empty = "━", "─"
        except UnicodeEncodeError:
            fill, empty = "#", "-"
        bar = fill * filled + empty * (width - filled)
        self._draw(prefix + bar + suffix)
