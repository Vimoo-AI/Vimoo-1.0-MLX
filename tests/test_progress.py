"""TTY replacement, honest sampling ETA, redirection, and interrupted cleanup."""

import io

import pytest

from vimoo_mlx.progress import TerminalProgress


class Terminal(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture
def terminal(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    stream = Terminal()
    reporter = TerminalProgress(stream=stream)
    monkeypatch.setattr(reporter, "_columns", lambda: 120)
    return reporter, stream


def test_terminal_refreshes_one_line_and_closes_before_other_output(terminal):
    reporter, stream = terminal
    with reporter:
        reporter.status("Loading model...")
        reporter("qwen", 1, 26)
        reporter("qwen", 26, 26)
        reporter("vision", 27, 27)
    output = stream.getvalue()
    assert "Encoding prompt" in output
    assert "Image features" in output
    assert "\n" not in output
    assert output.endswith("\r\x1b[2K")
    assert not reporter.visible


def test_sampling_bar_combines_steps_and_layers_and_waits_for_a_complete_step(terminal):
    reporter, stream = terminal
    now = [0.0]
    reporter.clock = lambda: now[0]
    reporter("step", 0, 12)
    now[0] = 5
    reporter("transformer", 20, 40)
    line = stream.getvalue().split("\r\x1b[2K")[-1]
    assert "step 1/12" in line
    assert "ETA --:--" in line
    now[0] = 10
    reporter("step", 1, 12)
    line = stream.getvalue().split("\r\x1b[2K")[-1]
    assert "ETA 01:50" in line
    now[0] = 15
    reporter("transformer", 20, 40)
    line = stream.getvalue().split("\r\x1b[2K")[-1]
    assert "step 2/12" in line
    assert "ETA 01:45" in line
    now[0] = 120
    reporter("step", 12, 12)
    assert "100%" in stream.getvalue().split("\r\x1b[2K")[-1]
    reporter("vae", 1, 5)
    assert "Decoding video" in stream.getvalue().split("\r\x1b[2K")[-1]


def test_fast_layer_updates_are_throttled_but_completion_is_drawn(terminal):
    reporter, stream = terminal
    now = [0.0]
    reporter.clock = lambda: now[0]
    reporter("qwen", 1, 26)
    first = stream.getvalue()
    now[0] = 0.01
    reporter("qwen", 2, 26)
    assert stream.getvalue() == first
    reporter("qwen", 26, 26)
    assert "100%" in stream.getvalue().split("\r\x1b[2K")[-1]


@pytest.mark.parametrize("columns", [40, 60, 80])
def test_progress_fits_narrow_terminals(terminal, monkeypatch, columns):
    reporter, stream = terminal
    monkeypatch.setattr(reporter, "_columns", lambda: columns)
    reporter("qwen", 26, 26)
    line = stream.getvalue().split("\r\x1b[2K")[-1]
    assert len(line) < columns
    assert "26/26" in line


@pytest.mark.parametrize("dumb", [False, True])
def test_redirected_or_dumb_terminal_logs_stages_and_steps_without_layer_spam(monkeypatch, dumb):
    monkeypatch.setenv("TERM", "dumb" if dumb else "xterm")
    stream = Terminal() if dumb else io.StringIO()
    with TerminalProgress(stream=stream) as reporter:
        reporter("qwen", 1, 26)
        reporter("qwen", 26, 26)
        reporter("step", 0, 12)
        for step in range(1, 13):
            reporter("transformer", 40, 40)
            reporter("step", step, 12)
        reporter("export", 0, 1)
        reporter("export", 1, 1)
    output = stream.getvalue()
    assert "\x1b" not in output
    assert "\r" not in output
    assert "transformer" not in output
    assert len(output.splitlines()) == 15
    assert "step 12/12" in output
    assert "Saving video" in output


@pytest.mark.parametrize("error", [RuntimeError("failed"), KeyboardInterrupt()])
def test_progress_clears_its_line_when_generation_raises(terminal, error):
    reporter, stream = terminal
    with pytest.raises(type(error)):
        with reporter:
            reporter.status("Loading model...")
            raise error
    assert stream.getvalue().endswith("\r\x1b[2K")
    assert not reporter.visible


@pytest.mark.parametrize("interrupt", [False, True])
def test_cli_cleans_progress_before_reporting_failure(monkeypatch, capsys, interrupt):
    from vimoo_mlx.cli import main
    from vimoo_mlx.config import ModelError
    from vimoo_mlx.pipeline import VimooPipeline
    import vimoo_mlx.video as video

    monkeypatch.setenv("TERM", "xterm")
    stream = Terminal()
    monkeypatch.setattr("sys.stderr", stream)
    monkeypatch.setattr(video, "check_output", lambda output: (output, None))

    class Pipe:
        def __call__(self, *args, progress, **kwargs):
            progress("step", 0, 12)
            progress("transformer", 20, 40)
            if interrupt:
                raise KeyboardInterrupt()
            raise ModelError("generation failed")

    monkeypatch.setattr(VimooPipeline, "from_pretrained", lambda model: Pipe())
    with pytest.raises(SystemExit) as error:
        main(["--model", "local", "--prompt", "hello", "--output", "video.mp4"])
    assert error.value.code == (130 if interrupt else 1)
    assert "\r\x1b[2Kvimoo-mlx:" in stream.getvalue()
    assert "Saved" not in capsys.readouterr().out
