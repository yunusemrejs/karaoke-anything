"""Enhanced LRC writer and parser."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import re

_TS_RE = re.compile(r"^(\d+):(\d{2})(?:\.(\d+))?$")
_LINE_TAG_RE = re.compile(r"\[(\d+:\d{2}(?:\.\d+)?)\]")
_WORD_TAG_RE = re.compile(r"<(\d+:\d{2}(?:\.\d+)?)>")
_OFFSET_RE = re.compile(r"^\[offset:([+-]?\d+(?:\.\d+)?)\]\s*$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class LyricWord:
    text: str
    start: float
    end: float
    join: bool = False


@dataclass(frozen=True, slots=True)
class LyricLine:
    start: float
    end: float
    words: tuple[LyricWord, ...]

    @property
    def text(self) -> str:
        return "".join((" " if i and not w.join else "") + w.text for i, w in enumerate(self.words))


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.xx, clamping negatives to 0 and rounding centiseconds first."""
    if not math.isfinite(seconds) or seconds <= 0.0:
        return "00:00.00"
    minutes, rem_cs = divmod(round(seconds * 100), 6000)
    secs, centis = divmod(rem_cs, 100)
    return f"{minutes:02d}:{secs:02d}.{centis:02d}"


def parse_timestamp(value: str) -> float:
    """Parse MM:SS, MM:SS.xx, MM:SS.xxx (or M:SS...) into seconds."""
    m = _TS_RE.match(value.strip())
    if m is None or int(m.group(2)) >= 60:
        raise ValueError(f"Invalid LRC timestamp: {value!r}")
    frac = float(f"0.{m.group(3)}") if m.group(3) else 0.0
    return int(m.group(1)) * 60.0 + int(m.group(2)) + frac


def format_lrc(lines: Sequence[LyricLine], *, title: str | None = None, enhanced: bool = True) -> str:
    """Serialize LyricLine objects into standard or word-timed Enhanced LRC."""
    out: list[str] = []
    if title and (clean := title.replace("\r", "").replace("\n", "").strip()):
        out.append(f"[ti:{clean}]")

    for line in sorted(lines, key=lambda ln: ln.start):
        if not line.text.strip():
            continue
        ts = f"[{format_timestamp(line.start)}]"
        if enhanced and line.words:
            body = "".join(
                f"{'' if (i == 0 or w.join) else ' '}<{format_timestamp(w.start)}>{w.text}"
                for i, w in enumerate(line.words)
            )
            out.append(ts + body)
        else:
            out.append(ts + line.text)
    return "\n".join(out) + "\n" if out else ""


def _parse_enhanced(body: str, line_start: float, shift: float) -> tuple[list[tuple[str, float, bool]], float | None]:
    matches = list(_WORD_TAG_RE.finditer(body))
    parsed: list[tuple[str, float, bool]] = []
    explicit_end: float | None = None
    prev_ws = False

    lead = body[: matches[0].start()]
    if lead.strip():
        parsed.append((lead.strip(), line_start, False))
        prev_ws = lead != lead.rstrip()

    for i, m in enumerate(matches):
        try:
            w_start = parse_timestamp(m.group(1)) + shift
        except ValueError:
            continue
        raw = body[m.end() : matches[i + 1].start() if i + 1 < len(matches) else len(body)]
        word_text = raw.strip()
        if not word_text:
            if i == len(matches) - 1 and parsed:
                explicit_end = w_start
            prev_ws = prev_ws or bool(raw)
            continue
        join = bool(parsed) and not (prev_ws or raw != raw.lstrip())
        parsed.append((word_text, w_start, join))
        prev_ws = raw != raw.rstrip()
    return parsed, explicit_end


def parse_lrc(content: str) -> list[LyricLine]:
    """Parse standard or Enhanced LRC content into sorted LyricLine objects."""
    offset_sec = 0.0
    entries: list[tuple[float, list[tuple[str, float, bool]] | None, float | None, str]] = []

    for raw_line in content.removeprefix("\ufeff").splitlines():
        s = raw_line.strip()
        if not s:
            continue
        if om := _OFFSET_RE.match(s):
            offset_sec = float(om.group(1)) / 1000.0
            continue
        pos, tags = 0, []
        while m := _LINE_TAG_RE.match(s, pos):
            try:
                tags.append(parse_timestamp(m.group(1)))
            except ValueError:
                break
            pos = m.end()
        if not tags:
            continue
        body = s[pos:]
        has_words = _WORD_TAG_RE.search(body) is not None
        for ts in tags:
            if has_words:
                w_raw, exp_end = _parse_enhanced(body, ts, ts - tags[0])
                entries.append((ts, w_raw or None, exp_end, body))
            else:
                entries.append((ts, None, None, body))

    shifted = sorted(
        (
            (
                max(0.0, ts - offset_sec),
                [(wt, max(0.0, ws - offset_sec), jn) for wt, ws, jn in w_raw] if w_raw else None,
                max(0.0, exp_end - offset_sec) if exp_end is not None else None,
                body,
            )
            for ts, w_raw, exp_end, body in entries
        ),
        key=lambda item: item[0],
    )

    lines: list[LyricLine] = []
    for idx, (start, w_raw, exp_end, body) in enumerate(shifted):
        next_start = shifted[idx + 1][0] if idx + 1 < len(shifted) else None
        if w_raw:
            words: list[LyricWord] = []
            for j, (wt, ws, jn) in enumerate(w_raw):
                if j + 1 < len(w_raw):
                    we = max(ws, w_raw[j + 1][1])
                elif exp_end is not None:
                    we = max(ws, exp_end)
                else:
                    we = max(ws, next_start) if next_start is not None else ws + 0.5
                words.append(LyricWord(wt, ws, we, jn))
            lines.append(LyricLine(start, max(start, words[-1].end), tuple(words)))
        else:
            end = max(start, next_start) if next_start is not None else start + 3.0
            tokens = body.strip().split() or [""]
            dur, n = max(0.0, end - start), len(tokens)
            words = [LyricWord(tok, start + dur * (j / n), start + dur * ((j + 1) / n)) for j, tok in enumerate(tokens)]
            lines.append(LyricLine(start, end, tuple(words)))
    return lines


def write_lrc(path: Path, lines: Sequence[LyricLine], *, title: str | None = None, enhanced: bool = True) -> Path:
    """Write lines to a UTF-8 LRC file and return the path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(format_lrc(lines, title=title, enhanced=enhanced), encoding="utf-8")
    return out


def read_lrc(path: Path) -> list[LyricLine]:
    """Read and parse a UTF-8 LRC file."""
    return parse_lrc(Path(path).read_text(encoding="utf-8"))


def lines_to_dicts(lines: Sequence[LyricLine]) -> list[dict]:
    """Convert LyricLine objects into JSON-serializable dictionaries."""
    return [
        {
            "start": ln.start,
            "end": ln.end,
            "text": ln.text,
            "words": [{"text": w.text, "start": w.start, "end": w.end, "join": w.join} for w in ln.words],
        }
        for ln in lines
    ]
