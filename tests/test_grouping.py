"""Unit tests for karaoke.pipeline.group_words_into_lines."""

from __future__ import annotations

from dataclasses import dataclass
import math

import pytest

from karaoke.pipeline import group_words_into_lines


@dataclass
class _Word:
    text: str
    start: float
    end: float
    join: bool = False


@dataclass
class _Piece:
    words: list[_Word]


def test_groups_piece_words_and_splits_on_pause_threshold() -> None:
    piece = _Piece(
        words=[
            _Word("stay", 0.0, 0.4),
            _Word("together", 1.2, 1.6),  # gap == 0.8s (<= 0.8 -> same line)
            _Word("split", 2.41, 2.9),  # gap == 0.81s (> 0.8 -> new line)
            _Word("here", 3.0, 3.4),
        ]
    )
    lines = group_words_into_lines([piece], max_pause=0.8)
    assert [ln.text for ln in lines] == ["stay together", "split here"]
    assert lines[0].start == pytest.approx(0.0)
    assert lines[0].end == pytest.approx(1.6)
    assert lines[1].start == pytest.approx(2.41)
    assert lines[1].end == pytest.approx(3.4)


@pytest.mark.parametrize("punct", [".", "!", "?", "…", ";"])
def test_terminal_punctuation_ends_line_inline_and_joined(punct: str) -> None:
    inline = [_Word(f"done{punct}", 0.0, 0.5), _Word("next", 0.6, 1.0)]
    lines_inline = group_words_into_lines(inline)
    assert [ln.text for ln in lines_inline] == [f"done{punct}", "next"]

    joined = [
        _Word("done", 0.0, 0.4),
        _Word(punct, 0.4, 0.5, join=True),
        _Word("next", 0.6, 1.0),
    ]
    lines_joined = group_words_into_lines(joined)
    assert [ln.text for ln in lines_joined] == [f"done{punct}", "next"]


def test_joined_token_never_starts_new_line_even_at_limits() -> None:
    # Near max_chars=10 and max_words=2; joined contraction and punctuation must stay attached.
    words = [
        _Word("hello", 0.0, 0.3),
        _Word("don", 0.4, 0.6),
        _Word("'t", 0.6, 0.7, join=True),
        _Word("!", 2.5, 2.6, join=True),  # even across a >0.8s pause
        _Word("after", 2.7, 3.0),
    ]
    lines = group_words_into_lines(words, max_chars=10, max_words=2, max_pause=0.8)
    assert [ln.text for ln in lines] == ["hello don't!", "after"]
    assert not lines[1].words[0].join


def test_soft_comma_break_at_65_percent_of_max_chars() -> None:
    # max_chars=20 -> 65% threshold is 13 chars.
    short_comma = [
        _Word("short,", 0.0, 0.4),  # 6 chars < 13 -> stays on line
        _Word("keep", 0.5, 0.8),
    ]
    assert [ln.text for ln in group_words_into_lines(short_comma, max_chars=20)] == ["short, keep"]

    long_comma = [
        _Word("twelve", 0.0, 0.3),
        _Word("chars", 0.4, 0.7),
        _Word(",", 0.7, 0.8, join=True),  # "twelve chars," == 13 chars >= 13 -> breaks
        _Word("next", 0.9, 1.2),
    ]
    assert [ln.text for ln in group_words_into_lines(long_comma, max_chars=20)] == [
        "twelve chars,",
        "next",
    ]


def test_hard_max_chars_and_max_words_limits() -> None:
    words = [_Word("alpha", 0.0, 0.2), _Word("beta", 0.3, 0.5), _Word("gamma", 0.6, 0.8)]
    by_chars = group_words_into_lines(words, max_chars=10, max_words=10)
    assert [ln.text for ln in by_chars] == ["alpha beta", "gamma"]

    by_words = group_words_into_lines(words, max_chars=100, max_words=2)
    assert [ln.text for ln in by_words] == ["alpha beta", "gamma"]


def test_piece_boundary_always_breaks_lines() -> None:
    pieces = [
        _Piece(words=[_Word("one", 0.0, 0.2)]),
        _Piece(words=[_Word("two", 0.25, 0.4)]),
    ]
    lines = group_words_into_lines(pieces, max_pause=5.0, max_chars=100, max_words=20)
    assert [ln.text for ln in lines] == ["one", "two"]


def test_empty_whitespace_and_timestamp_sanitization() -> None:
    assert group_words_into_lines([]) == []
    assert group_words_into_lines([_Piece(words=[])]) == []

    words = [
        _Word("   ", 0.0, 0.1),
        _Word("clamped", -2.5, -1.0),
        _Word("inverted", 3.0, 2.0),
    ]
    lines = group_words_into_lines(words, max_pause=10.0)
    assert len(lines) == 1
    assert lines[0].text == "clamped inverted"
    assert lines[0].words[0].start == 0.0
    assert lines[0].words[0].end == 0.0
    assert lines[0].words[1].start == 3.0
    assert lines[0].words[1].end == 3.0


@pytest.mark.parametrize(
    ("start", "end"),
    [(math.nan, 1.0), (0.0, math.inf), (-math.inf, 1.0)],
)
def test_non_finite_timestamp_raises(start: float, end: float) -> None:
    with pytest.raises(ValueError, match="Non-finite timestamp"):
        group_words_into_lines([_Word("bad", start, end)])


def test_invalid_grouping_parameters_raise() -> None:
    with pytest.raises(ValueError):
        group_words_into_lines([], max_pause=-0.1)
    with pytest.raises(ValueError):
        group_words_into_lines([], max_chars=0)
    with pytest.raises(ValueError):
        group_words_into_lines([], max_words=0)
