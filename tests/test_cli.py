"""Unit tests for karaoke CLI, config resolution, and terminal player helpers."""

from __future__ import annotations

from pathlib import Path
import struct

import pytest

from karaoke import __version__
from karaoke.cli import main
from karaoke.lrc import LyricLine, LyricWord
from karaoke.pipeline import (
    DEFAULT_ASR_MODEL,
    _WEIGHT_SENTINEL,
    resolve_asr_model,
    resolve_device,
    resolve_weights_dir,
)
from karaoke.player import active_line_index, render_frame, wav_duration


def _write_wav(path: Path, *, audio_format: int, bps: int, sample_rate: int, channels: int, frames: int) -> Path:
    bytes_per_sample = bps // 8
    data_len = frames * channels * bytes_per_sample
    byte_rate = sample_rate * channels * bytes_per_sample
    block_align = channels * bytes_per_sample
    fmt_chunk = struct.pack(
        "<4sIHHIIHH", b"fmt ", 16, audio_format, channels, sample_rate, byte_rate, block_align, bps
    )
    data_chunk = struct.pack("<4sI", b"data", data_len) + (b"\x00" * data_len)
    riff = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(data_chunk), b"WAVE")
    path.write_bytes(riff + fmt_chunk + data_chunk)
    return path


def test_cli_help_and_version_exit_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_help:
        main(["--help"])
    assert exc_help.value.code == 0
    assert "karaoke" in capsys.readouterr().out.lower()

    with pytest.raises(SystemExit) as exc_ver:
        main(["--version"])
    assert exc_ver.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_cli_missing_args_and_nonexistent_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    assert "usage:" in capsys.readouterr().err.lower()

    missing = tmp_path / "does-not-exist.mp3"
    assert main([str(missing)]) == 1
    assert "not found" in capsys.readouterr().err.lower()

    assert main(["ui", str(missing)]) == 1
    assert "not found" in capsys.readouterr().err.lower()


def test_resolve_device_explicit_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KARAOKE_DEVICE", raising=False)
    assert resolve_device("CPU") == "cpu"
    assert resolve_device("mps") == "mps"

    monkeypatch.setenv("KARAOKE_DEVICE", "cuda")
    assert resolve_device() == "cuda"
    assert resolve_device("auto") == "cuda"
    assert resolve_device("cpu") == "cpu"


def test_resolve_weights_dir_priority_and_local_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("KARAOKE_WEIGHTS_DIR", raising=False)

    explicit = tmp_path / "explicit-weights"
    assert resolve_weights_dir(explicit) == explicit

    env_dir = tmp_path / "env-weights"
    monkeypatch.setenv("KARAOKE_WEIGHTS_DIR", str(env_dir))
    assert resolve_weights_dir() == env_dir
    assert resolve_weights_dir(explicit) == explicit

    monkeypatch.delenv("KARAOKE_WEIGHTS_DIR", raising=False)
    local_weights = tmp_path / "weights"
    local_weights.mkdir()
    (local_weights / _WEIGHT_SENTINEL).write_bytes(b"stub")
    monkeypatch.chdir(tmp_path)
    assert resolve_weights_dir() == local_weights


@pytest.mark.parametrize(
    ("language", "override", "expected"),
    [
        ("en", None, "en-es-it-pt"),
        ("fr", None, "fr-de"),
        ("tr", None, "tr-az"),
        ("es-MX", None, "en-es-it-pt"),
        ("xx", None, DEFAULT_ASR_MODEL),
        ("en", "custom-pack", "custom-pack"),
    ],
)
def test_resolve_asr_model(language: str, override: str | None, expected: str) -> None:
    assert resolve_asr_model(language, override) == expected


def test_active_line_index_boundaries() -> None:
    lines = [
        LyricLine(2.0, 4.0, (LyricWord("First", 2.0, 4.0),)),
        LyricLine(5.0, 7.0, (LyricWord("Second", 5.0, 7.0),)),
    ]
    assert active_line_index([], 1.0) is None
    assert active_line_index(lines, 1.99) is None
    assert active_line_index(lines, 2.0) == 0
    assert active_line_index(lines, 4.5) == 0
    assert active_line_index(lines, 5.0) == 1
    assert active_line_index(lines, 99.0) == 1


def test_render_frame_states_and_compact_terminal() -> None:
    lines = [
        LyricLine(2.0, 4.0, (LyricWord("Hello", 2.0, 3.0), LyricWord("world", 3.0, 4.0))),
        LyricLine(5.0, 7.0, (LyricWord("Next", 5.0, 6.0), LyricWord("line", 6.0, 7.0))),
    ]
    intro = render_frame(lines, 0.5, 10.0, title="My Song", width=60, height=18)
    assert "instrumental" in intro
    assert "My Song" in intro
    assert "00:00 / 00:10" in intro

    active = render_frame(lines, 2.5, 10.0, title="My Song", width=60, height=18, paused=True)
    assert "[PAUSED]" in active
    assert "Hello" in active
    assert "world" in active
    assert "Next line" in active

    # Tiny terminal must not raise
    tiny = render_frame(lines, 2.5, 10.0, title="Very Long Song Title", width=10, height=5)
    assert tiny.startswith("\x1b[H")


def test_wav_duration_pcm16_float32_and_corrupt(tmp_path: Path) -> None:
    pcm16 = _write_wav(tmp_path / "pcm16.wav", audio_format=1, bps=16, sample_rate=16000, channels=2, frames=32000)
    assert wav_duration(pcm16) == pytest.approx(2.0)

    flt32 = _write_wav(tmp_path / "flt32.wav", audio_format=3, bps=32, sample_rate=44100, channels=2, frames=44100)
    assert wav_duration(flt32) == pytest.approx(1.0)

    corrupt = tmp_path / "bad.wav"
    corrupt.write_bytes(b"NOT_A_WAV")
    assert wav_duration(corrupt) == 0.0
    assert wav_duration(tmp_path / "missing.wav") == 0.0
