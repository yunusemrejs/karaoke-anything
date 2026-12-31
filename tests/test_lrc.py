"""Unit tests for karaoke.lrc timestamp, formatting, and parsing."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from karaoke.lrc import (
    LyricLine,
    LyricWord,
    format_lrc,
    format_timestamp,
    lines_to_dicts,
    parse_lrc,
    parse_timestamp,
    read_lrc,
    write_lrc,
)

_WORD_TAG_STRIP_RE = re.compile(r"<\d+:\d{2}(?:\.\d+)?>")


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.0, "00:00.00"),
        (-3.5, "00:00.00"),
        (-0.001, "00:00.00"),
        (59.999, "01:00.00"),
        (59.995, "01:00.00"),
        (125.04, "02:05.04"),
        (3661.25, "61:01.25"),
        (math.nan, "00:00.00"),
        (math.inf, "00:00.00"),
        (-math.inf, "00:00.00"),
    ],
)
def test_format_timestamp_boundaries(seconds: float, expected: str) -> None:
    assert format_timestamp(seconds) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("00:00", 0.0),
        ("01:05", 65.0),
        ("02:05.04", 125.04),
        ("00:12.345", 12.345),
        ("120:59.99", 7259.99),
        (" 00:09.5 ", 9.5),
    ],
)
def test_parse_timestamp_valid(raw: str, expected: float) -> None:
    assert parse_timestamp(raw) == pytest.approx(expected)


@pytest.mark.parametrize("bad", ["00:60.00", "01:99", "not-a-time", "00:1.00", "-01:00.00", ""])
def test_parse_timestamp_invalid(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_timestamp(bad)


def test_format_lrc_sorts_ascending_and_sanitizes_title() -> None:
    late = LyricLine(10.0, 12.0, (LyricWord("Second", 10.0, 12.0),))
    early = LyricLine(2.5, 4.0, (LyricWord("First", 2.5, 4.0),))
    blank = LyricLine(5.0, 6.0, (LyricWord("   ", 5.0, 6.0),))

    text = format_lrc([late, blank, early], title="My\r\nSong")
    rows = text.splitlines()
    assert rows[0] == "[ti:MySong]"
    assert rows[1].startswith("[00:02.50]")
    assert rows[2].startswith("[00:10.00]")
    assert len(rows) == 3


def test_enhanced_roundtrip_with_joined_punctuation_and_contractions() -> None:
    lines = [
        LyricLine(
            1.2,
            3.0,
            (
                LyricWord("Hello", 1.2, 1.6),
                LyricWord(",", 1.6, 1.7, join=True),
                LyricWord("world", 1.8, 2.5),
                LyricWord("!", 2.5, 2.6, join=True),
            ),
        ),
        LyricLine(
            4.0,
            5.5,
            (
                LyricWord("don", 4.0, 4.4),
                LyricWord("'t", 4.4, 4.8, join=True),
                LyricWord("stop", 4.9, 5.5),
            ),
        ),
    ]

    lrc_text = format_lrc(lines, title="Greeting", enhanced=True)
    assert "[00:01.20]<00:01.20>Hello<00:01.60>, <00:01.80>world<00:02.50>!" in lrc_text
    assert "[00:04.00]<00:04.00>don<00:04.40>'t <00:04.90>stop" in lrc_text

    # Stripping <...> tags yields exact standard LRC lyric text.
    stripped = _WORD_TAG_STRIP_RE.sub("", lrc_text)
    assert stripped == format_lrc(lines, title="Greeting", enhanced=False)

    parsed = parse_lrc(lrc_text)
    assert [ln.text for ln in parsed] == ["Hello, world!", "don't stop"]
    assert [w.join for w in parsed[0].words] == [False, True, False, True]
    assert [w.join for w in parsed[1].words] == [False, True, False]
    assert [w.start for w in parsed[0].words] == pytest.approx([1.2, 1.6, 1.8, 2.5])


def test_parse_standard_lrc_multi_timestamp_and_offset() -> None:
    content = (
        "[ti:Test]\n"
        "[offset:500]\n"
        "[00:00.20]Intro line\n"
        "[00:10.00][01:10.00]Chorus here\n"
    )
    lines = parse_lrc(content)
    assert len(lines) == 3
    # 0.20 - 0.50 clamps to 0.0
    assert lines[0].start == pytest.approx(0.0)
    assert lines[0].text == "Intro line"
    assert lines[1].start == pytest.approx(9.5)
    assert lines[1].text == "Chorus here"
    assert lines[2].start == pytest.approx(69.5)
    assert lines[2].text == "Chorus here"
    assert [w.text for w in lines[1].words] == ["Chorus", "here"]


def test_parse_bom_crlf_and_multilingual_unicode() -> None:
    samples = [
        "İstanbul'da Öğle Üstü Ğ Ç Ş",
        "東京の夜に歌おう",
        "Привет, мир!",
        "Canción rápida — cœur d'été",
        "Sing along 🎤✨",
    ]
    raw = "\ufeff" + "\r\n".join(f"[00:{i * 5:02d}.00]{text}" for i, text in enumerate(samples)) + "\r\n"
    parsed = parse_lrc(raw)
    assert [ln.text for ln in parsed] == samples


def test_write_read_lrc_roundtrip_and_lines_to_dicts(tmp_path: Path) -> None:
    lines = [
        LyricLine(
            0.5,
            2.0,
            (
                LyricWord("Şarkı", 0.5, 1.1),
                LyricWord("söyle", 1.2, 1.9),
                LyricWord("!", 1.9, 2.0, join=True),
            ),
        ),
    ]
    lrc_path = write_lrc(tmp_path / "nested" / "song.lrc", lines, title="Şarkı")
    assert lrc_path.is_file()

    reloaded = read_lrc(lrc_path)
    assert len(reloaded) == 1
    assert reloaded[0].text == "Şarkı söyle!"

    as_dicts = lines_to_dicts(reloaded)
    assert len(as_dicts) == 1
    entry = as_dicts[0]
    assert set(entry.keys()) == {"start", "end", "text", "words"}
    assert entry["text"] == "Şarkı söyle!"
    assert entry["start"] == pytest.approx(0.5)
    assert len(entry["words"]) == 3
    assert entry["words"][2] == {
        "text": "!",
        "start": pytest.approx(1.9),
        "end": pytest.approx(reloaded[0].words[2].end),
        "join": True,
    }


def test_parse_lrc_equal_timestamps_mixed_enhanced_and_plain() -> None:
    raw = (
        "[00:05.00]<00:05.00>Enhanced <00:05.50>line\n"
        "[00:05.00]Plain line at same timestamp\n"
    )
    parsed = parse_lrc(raw)
    assert len(parsed) == 2
    assert parsed[0].text == "Enhanced line"
    assert parsed[1].text == "Plain line at same timestamp"
