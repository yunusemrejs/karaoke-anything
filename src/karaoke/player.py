"""Terminal ANSI karaoke player with audio sync."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from contextlib import suppress
import os, select, shutil, signal, struct, subprocess, sys, termios, time, tty, unicodedata
from pathlib import Path

from karaoke.lrc import LyricLine, read_lrc

_RESET, _DIM = "\x1b[0m", "\x1b[2m"
_AMBER, _TRACK_BG = "\x1b[38;5;214m", "\x1b[38;5;240m"
_SUNG, _UNSUNG, _UPCOMING = "\x1b[1;38;5;214m", "\x1b[1;97m", "\x1b[38;5;245m"


def find_audio_player() -> list[str] | None:
    """Return CLI audio player command (prefers afplay, falls back to ffplay)."""
    if afplay := shutil.which("afplay"):
        return [afplay]
    if ffplay := shutil.which("ffplay"):
        return [ffplay, "-nodisp", "-autoexit", "-loglevel", "quiet"]
    return None


def wav_duration(path: Path) -> float:
    """Parse RIFF/WAVE header (PCM 16/24/32 & 32/64-bit IEEE float) in O(1) I/O."""
    try:
        with Path(path).open("rb") as fh:
            head = fh.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
                return 0.0
            byte_rate, data_size = 0, -1
            for _ in range(1024):
                if len(hdr := fh.read(8)) < 8:
                    break
                cid, csize = struct.unpack("<4sI", hdr)
                if cid == b"fmt " and csize >= 16 and len(fmt := fh.read(16)) == 16:
                    _, ch, sr, br, align, bps = struct.unpack("<HHIIHH", fmt)
                    byte_rate = br or (sr * (align or ch * (bps // 8)))
                    skip = csize - 16 + (csize & 1)
                else:
                    data_size = csize if cid == b"data" else data_size
                    skip = csize + (csize & 1)
                if byte_rate > 0 and data_size >= 0:
                    return data_size / byte_rate if data_size > 0 else 0.0
                fh.seek(skip, os.SEEK_CUR)
    except (OSError, struct.error, ValueError):
        pass
    return 0.0


def active_line_index(lines: Sequence[LyricLine], now: float) -> int | None:
    """Return index of the last line with start <= now via O(log N) binary search."""
    idx = bisect_right(lines, now, key=lambda ln: ln.start) - 1 if lines else -1
    return idx if idx >= 0 else None


def _cw(ch: str) -> int:
    return 0 if unicodedata.combining(ch) else (2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1)


def _trunc(text: str, max_w: int) -> tuple[str, int]:
    if max_w <= 0:
        return "", 0
    out, used = [], 0
    for ch in text:
        w = _cw(ch)
        if used + w > max_w:
            while out and used + 1 > max_w:
                used -= _cw(out.pop())
            return "".join(out) + "…", used + 1
        out.append(ch)
        used += w
    return text, used


def _center(styled: str, vis_w: int, width: int) -> str:
    return (" " * max(0, (width - vis_w) // 2)) + styled


def _render_active(line: LyricLine, now: float, max_w: int) -> tuple[str, int]:
    if not line.text.strip():
        msg, vw = _trunc("♪  instrumental  ♪", max_w)
        return f"{_AMBER}{msg}{_RESET}", vw
    cap = max_w if sum(_cw(ch) for ch in line.text) <= max_w else (max(0, max_w - 1) if max_w > 1 else max_w)
    parts, cur, used, over = [], "", 0, False
    for i, w in enumerate(line.words):
        st = _SUNG if w.start <= now else _UNSUNG
        for ch in ((" " if i > 0 and not w.join else "") + w.text):
            if used + (cw := _cw(ch)) > cap:
                over = True
                break
            if st != cur:
                parts.append(st); cur = st
            parts.append(ch); used += cw
        if over:
            break
    if over and max_w > 1:
        parts.append(f"{_DIM}…"); used += 1
    return "".join(parts) + _RESET, used


def render_frame(
    lines: Sequence[LyricLine], now: float, duration: float, *,
    title: str = "", width: int = 80, height: int = 24, paused: bool = False,
) -> str:
    """Render a dark-friendly ANSI terminal frame for the current playback time."""
    w, h = max(1, width), max(1, height)
    margin = 2 if w >= 24 else (1 if w >= 8 else 0)
    inner_w, pad = max(1, w - margin * 2), " " * margin
    cs, ds = int(max(0.0, now)), int(max(0.0, duration))
    right, rcol = f"{'[PAUSED] ' if paused else ''}{cs // 60:02d}:{cs % 60:02d} / {ds // 60:02d}:{ds % 60:02d}", (_AMBER if paused else _DIM)
    rw = sum(_cw(c) for c in right)
    left, lw = _trunc(title.strip(), max(0, inner_w - rw - 2))
    top = (
        f"{pad}{rcol}{_trunc(right, inner_w)[0]}{_RESET}"
        if lw + rw >= inner_w
        else f"{pad}{_UNSUNG}{left}{_RESET}{' ' * max(1, inner_w - lw - rw)}{rcol}{right}{_RESET}"
    )

    filled = min(inner_w, round((min(1.0, max(0.0, now / duration)) if duration > 0.0 else 0.0) * inner_w))
    bar = f"{pad}{_AMBER}{'━' * filled}{_TRACK_BG}{'─' * (inner_w - filled)}{_RESET}"

    idx, stage, n_next, spacious = active_line_index(lines, now), [], (3 if h >= 18 else 2), (h >= 14)
    def _styled(txt: str, style: str) -> str:
        t, vw = _trunc(txt, inner_w)
        return _center(f"{style}{t}{_RESET}", vw, w)

    if idx is None:
        stage = [_styled("♪  instrumental  ♪", _AMBER), *([""] if spacious and lines else [])]
        stage.extend(_styled(ln.text, _UPCOMING) for ln in lines[:n_next])
    else:
        prev = lines[max(0, idx - 2) : idx] if h >= 10 else ()
        gap = [""] if spacious else []
        stage = ([""] * (2 - len(prev)) if h >= 12 else []) + [_styled(ln.text, _DIM) for ln in prev] + gap
        stage.append(_center(*_render_active(lines[idx], now, inner_w), w))
        stage.extend(gap + [_styled(ln.text, _UPCOMING) for ln in lines[idx + 1 : idx + 1 + n_next]])

    stage_h = max(0, h - 4)
    stage = stage[:stage_h]
    top_pad = (stage_h - len(stage)) // 2
    foot = _styled("Space pause · q / Ctrl+C quit", _DIM)
    rows = [top, bar, "", *([""] * top_pad), *stage, *([""] * max(0, stage_h - top_pad - len(stage))), foot]
    return "\x1b[H" + "\n".join(r + "\x1b[K" for r in rows[:h])


def play_karaoke(
    instrumental_path: Path, lrc_path: Path, *, title: str | None = None, duration: float | None = None,
) -> int:
    """Play instrumental audio alongside a synchronized terminal karaoke display."""
    audio_path, lyrics_path, player_cmd = Path(instrumental_path), Path(lrc_path), find_audio_player()
    if player_cmd is None or not audio_path.is_file() or not lyrics_path.is_file():
        msg = (
            "no audio player found (install afplay or ffplay)."
            if player_cmd is None
            else (f"audio file not found: {audio_path}" if not audio_path.is_file() else f"lyrics file not found: {lyrics_path}")
        )
        print(f"Error: {msg}", file=sys.stderr)
        return 1
    lines = read_lrc(lyrics_path)
    dur = duration if (duration is not None and duration > 0.0) else wav_duration(audio_path)
    dur = dur if dur > 0.0 else ((lines[-1].end + 2.0) if lines else 0.0)
    display_title = title if title is not None else audio_path.stem

    stop = [False]
    prev_int, prev_term = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))

    proc: subprocess.Popen[bytes] | None = None
    old_tty: list | None = None
    out_tty, in_tty = sys.stdout.isatty(), sys.stdin.isatty()
    in_fd, alt_on, paused = (sys.stdin.fileno() if in_tty else -1), False, False
    try:
        if out_tty:
            sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J"); sys.stdout.flush(); alt_on = True
        if in_tty:
            old_tty = termios.tcgetattr(in_fd); tty.setcbreak(in_fd)
        proc = subprocess.Popen([*player_cmd, str(audio_path)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t0, pause_t0, paused_total = time.monotonic(), 0.0, 0.0
        while not stop[0] and (paused or proc.poll() is None):
            now = (pause_t0 if paused else time.monotonic()) - t0 - paused_total
            if out_tty:
                cols, rows = shutil.get_terminal_size((80, 24))
                sys.stdout.write(render_frame(lines, now, dur, title=display_title, width=cols, height=rows, paused=paused)); sys.stdout.flush()
            if not in_tty:
                time.sleep(0.05); continue
            try:
                ready, _, _ = select.select([in_fd], [], [], 0.033)
            except (InterruptedError, OSError):
                continue
            if not ready:
                continue
            if (key := os.read(in_fd, 1)) in (b"q", b"Q", b"\x03", b""):
                break
            if key == b" " and hasattr(signal, "SIGSTOP"):
                if proc.poll() is not None:
                    break
                with suppress(ProcessLookupError):
                    proc.send_signal(signal.SIGCONT if paused else signal.SIGSTOP)
                    paused_total += (time.monotonic() - pause_t0) if paused else 0.0
                    pause_t0 = pause_t0 if paused else time.monotonic()
                    paused = not paused
    finally:
        if proc is not None:
            if paused and hasattr(signal, "SIGCONT"):
                with suppress(ProcessLookupError): proc.send_signal(signal.SIGCONT)
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill(); proc.wait(timeout=1.0)
        if old_tty is not None:
            termios.tcsetattr(in_fd, termios.TCSADRAIN, old_tty)
        if alt_on:
            sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l"); sys.stdout.flush()
        signal.signal(signal.SIGINT, prev_int); signal.signal(signal.SIGTERM, prev_term)
    return 0
