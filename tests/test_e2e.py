"""End-to-end slow test exercising full vocal separation + ASR pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from karaoke.lrc import read_lrc
from karaoke.pipeline import process_song
from karaoke.player import wav_duration

FIXTURE_MP3 = Path(__file__).resolve().parents[1] / "fixtures" / "wikipedia-song-45s.mp3"


@pytest.mark.slow
def test_e2e_process_song_wikipedia_fixture(tmp_path: Path) -> None:
    if not FIXTURE_MP3.is_file():
        pytest.skip(f"Fixture missing: {FIXTURE_MP3}")

    out_dir = tmp_path / "out"
    result = process_song(FIXTURE_MP3, out_dir)

    instrumental = out_dir / "instrumental.wav"
    vocals = out_dir / "vocals.wav"
    lrc_path = out_dir / "song.lrc"

    assert instrumental.is_file() and instrumental.stat().st_size > 0
    assert vocals.is_file() and vocals.stat().st_size > 0
    assert lrc_path.is_file() and lrc_path.stat().st_size > 0

    lines = read_lrc(lrc_path)
    assert len(lines) >= 1

    duration = result.duration or wav_duration(instrumental)
    assert duration > 0.0

    for i, line in enumerate(lines):
        assert line.start >= 0.0
        assert line.start <= duration + 1.0
        if i > 0:
            assert lines[i - 1].start <= line.start
