"""Unit and security tests for karaoke.server localhost HTTP server."""

from __future__ import annotations

from collections.abc import Iterator
import http.client
import json
from pathlib import Path
import struct
import threading
import time
from typing import Any

import pytest

from karaoke.lrc import LyricLine, LyricWord, write_lrc
from karaoke.pipeline import KaraokeResult
from karaoke.server import KaraokeHTTPServer, MAX_UPLOAD_BYTES, create_server


def _write_pcm16_wav(path: Path, *, sample_rate: int = 8000, channels: int = 1, frames: int = 800) -> bytes:
    """Write a tiny synthetic 16-bit PCM WAV file using struct (zero external deps)."""
    data = b"\x00\x00" * (frames * channels)
    byte_rate = sample_rate * channels * 2
    block_align = channels * 2
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, channels, sample_rate, byte_rate, block_align, 16)
    data_chunk = struct.pack("<4sI", b"data", len(data)) + data
    riff = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(data_chunk), b"WAVE")
    raw = riff + fmt_chunk + data_chunk
    path.write_bytes(raw)
    return raw


def _make_fake_karaoke_dir(root: Path, *, title: str = "Demo Song") -> tuple[Path, bytes, str]:
    root.mkdir(parents=True, exist_ok=True)
    wav_bytes = _write_pcm16_wav(root / "instrumental.wav", sample_rate=8000, channels=1, frames=16000)
    _write_pcm16_wav(root / "vocals.wav", sample_rate=8000, channels=1, frames=16000)
    lines = [
        LyricLine(0.5, 1.5, (LyricWord("Hello", 0.5, 1.0), LyricWord("world", 1.0, 1.5))),
    ]
    lrc_path = write_lrc(root / "song.lrc", lines, title=title, enhanced=True)
    return root, wav_bytes, lrc_path.read_text(encoding="utf-8")


def _start_server(**kwargs: Any) -> tuple[KaraokeHTTPServer, threading.Thread, int]:
    srv = create_server(port=0, **kwargs)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    return srv, thread, srv.server_address[1]


def _stop_server(srv: KaraokeHTTPServer, thread: threading.Thread) -> None:
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=2.0)


def _request(
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, data
    finally:
        conn.close()


@pytest.mark.parametrize("host", ["0.0.0.0", "localhost", "::1", "192.168.1.2"])
def test_refuses_non_loopback_host(host: str) -> None:
    with pytest.raises(ValueError, match="127.0.0.1"):
        create_server(host=host, port=0)


def test_serves_root_health_and_preloaded_job_endpoints(tmp_path: Path) -> None:
    kdir, wav_bytes, lrc_text = _make_fake_karaoke_dir(tmp_path / "demo-karaoke")
    srv, thread, port = _start_server(preload_dir=kdir)
    try:
        status, hdrs, body = _request(port, "GET", "/")
        assert status == 200
        assert "text/html" in hdrs["content-type"]
        assert b"<html" in body.lower()

        status, _, body = _request(port, "GET", "/api/health")
        assert status == 200
        assert json.loads(body) == {"ok": True}

        status, _, body = _request(port, "GET", "/api/jobs")
        assert status == 200
        payload = json.loads(body)
        assert len(payload["jobs"]) == 1
        job = payload["jobs"][0]
        assert job["status"] == "ready"
        assert job["title"] == "Demo Song"
        assert job["has_vocals"] is True
        assert job["duration"] == pytest.approx(2.0)
        assert "out_dir" not in job
        assert str(tmp_path) not in body.decode("utf-8")

        jid = job["id"]

        # Full audio GET + Accept-Ranges
        status, hdrs, body = _request(port, "GET", f"/api/jobs/{jid}/audio/instrumental")
        assert status == 200
        assert hdrs["accept-ranges"] == "bytes"
        assert body == wav_bytes

        # Partial Range request
        status, hdrs, body = _request(
            port, "GET", f"/api/jobs/{jid}/audio/instrumental", headers={"Range": "bytes=0-31"}
        )
        assert status == 206
        assert len(body) == 32
        assert body == wav_bytes[:32]
        assert hdrs["content-range"] == f"bytes 0-31/{len(wav_bytes)}"

        # Invalid Range -> 416
        status, hdrs, _ = _request(
            port,
            "GET",
            f"/api/jobs/{jid}/audio/instrumental",
            headers={"Range": f"bytes={len(wav_bytes) + 100}-{len(wav_bytes) + 200}"},
        )
        assert status == 416
        assert hdrs["content-range"] == f"bytes */{len(wav_bytes)}"

        # LRC download
        status, hdrs, body = _request(port, "GET", f"/api/jobs/{jid}/song.lrc")
        assert status == 200
        assert hdrs["content-disposition"].startswith("attachment;")
        assert body.decode("utf-8") == lrc_text
    finally:
        _stop_server(srv, thread)


def test_post_job_with_fake_processor_reaches_ready(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    def fake_processor(
        audio_path: Path,
        out_dir: Path | None = None,
        *,
        language: str = "en",
        device: str | None = None,
        weights_dir: Path | None = None,
        asr_model: str | None = None,
        threads: int = 4,
        on_progress: Any = None,
    ) -> KaraokeResult:
        seen.update(language=language, asr_model=asr_model, threads=threads)
        target = out_dir or (tmp_path / "out")
        if on_progress:
            on_progress("separating", 0.5, "Fake separating")
            on_progress("transcribing", 0.9, "Fake transcribing")
        _make_fake_karaoke_dir(target, title=audio_path.stem)
        lines = (LyricLine(0.2, 1.0, (LyricWord("La", 0.2, 0.6), LyricWord("la", 0.6, 1.0))),)
        return KaraokeResult(
            out_dir=target,
            instrumental=target / "instrumental.wav",
            vocals=target / "vocals.wav",
            lrc=target / "song.lrc",
            title=audio_path.stem,
            duration=2.0,
            lines=lines,
        )

    srv, thread, port = _start_server(
        out_dir=tmp_path / "jobs", asr_model="tr-az", threads=2, processor=fake_processor
    )
    try:
        status, _, body = _request(
            port,
            "POST",
            "/api/jobs?language=tr",
            body=b"ID3fake-mp3-bytes",
            headers={"X-Filename": "my_track.mp3", "Content-Type": "application/octet-stream"},
        )
        assert status == 202
        created = json.loads(body)
        jid = created["id"]
        assert created["language"] == "tr"

        deadline = time.monotonic() + 3.0
        snap: dict[str, Any] = created
        while time.monotonic() < deadline:
            st, _, raw = _request(port, "GET", f"/api/jobs/{jid}")
            assert st == 200
            snap = json.loads(raw)
            if snap["status"] in ("ready", "error"):
                break
            time.sleep(0.02)

        assert snap["status"] == "ready"
        assert len(snap["lines"]) == 1
        assert snap["lines"][0]["text"] == "La la"
        assert "out_dir" not in snap
        assert seen == {"language": "tr", "asr_model": "tr-az", "threads": 2}
    finally:
        _stop_server(srv, thread)


def test_post_job_processor_failure_sets_error_status(tmp_path: Path) -> None:
    def failing_processor(*_args: Any, **_kwargs: Any) -> KaraokeResult:
        raise RuntimeError("boom")

    srv, thread, port = _start_server(out_dir=tmp_path / "jobs", processor=failing_processor)
    try:
        status, _, body = _request(
            port, "POST", "/api/jobs", body=b"fake", headers={"X-Filename": "broken.mp3"}
        )
        assert status == 202
        jid = json.loads(body)["id"]

        deadline = time.monotonic() + 3.0
        snap: dict[str, Any] = {}
        while time.monotonic() < deadline:
            _, _, raw = _request(port, "GET", f"/api/jobs/{jid}")
            snap = json.loads(raw)
            if snap["status"] in ("ready", "error"):
                break
            time.sleep(0.01)

        assert snap["status"] == "error"
        assert snap["error"] == "boom"
    finally:
        _stop_server(srv, thread)


@pytest.fixture(scope="module")
def security_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[int, str]]:
    kdir, _, _ = _make_fake_karaoke_dir(tmp_path_factory.mktemp("sec") / "sec-karaoke")
    srv, thread, port = _start_server(preload_dir=kdir)
    try:
        _, _, raw = _request(port, "GET", "/api/jobs")
        jid = json.loads(raw)["jobs"][0]["id"]
        yield port, jid
    finally:
        _stop_server(srv, thread)


@pytest.mark.parametrize(
    "path",
    [
        "/api/jobs/../etc/passwd",
        "/api/jobs/..%2Fetc%2Fpasswd",
        "/api/jobs/not-hex-id/song.lrc",
    ],
)
def test_security_rejects_path_traversal_job_id(security_server: tuple[int, str], path: str) -> None:
    port, _ = security_server
    status, _, _ = _request(port, "GET", path)
    assert status == 400


@pytest.mark.parametrize(
    ("stem", "expected"),
    [("../../secret", 404), ("..%2F..%2Fsecret", 400), ("other", 400)],
)
def test_security_rejects_invalid_audio_stem(
    security_server: tuple[int, str], stem: str, expected: int
) -> None:
    port, jid = security_server
    status, _, _ = _request(port, "GET", f"/api/jobs/{jid}/audio/{stem}")
    assert status == expected


@pytest.mark.parametrize("filename", ["malware.exe", "notes.txt", "", "..", "bad\x00.mp3"])
def test_security_rejects_unsupported_upload_extension(security_server: tuple[int, str], filename: str) -> None:
    port, _ = security_server
    headers = {"X-Filename": filename} if filename else {}
    status, _, _ = _request(port, "POST", "/api/jobs", body=b"abc", headers=headers)
    assert status == 400


def test_security_rejects_empty_upload_and_invalid_language(security_server: tuple[int, str]) -> None:
    port, _ = security_server
    status, _, _ = _request(
        port, "POST", "/api/jobs", body=b"", headers={"X-Filename": "song.mp3", "Content-Length": "0"}
    )
    assert status == 400

    status, _, _ = _request(
        port,
        "POST",
        "/api/jobs?language=en;rm%20-rf%20/",
        body=b"abc",
        headers={"X-Filename": "song.mp3"},
    )
    assert status == 400


def test_security_rejects_oversized_content_length_413(security_server: tuple[int, str]) -> None:
    port, _ = security_server
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest("POST", "/api/jobs")
        conn.putheader("X-Filename", "huge.mp3")
        conn.putheader("Content-Length", str(MAX_UPLOAD_BYTES + 1))
        conn.endheaders()
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 413
    finally:
        conn.close()


def test_web_ui_play_pause_and_seek_contracts(security_server: tuple[int, str]) -> None:
    """Static regression checks for SVG play/pause icon toggling and seek state sync."""
    port, _ = security_server
    status, _, body = _request(port, "GET", "/")
    assert status == 200
    html = body.decode("utf-8")

    # SVGElement lacks HTMLElement.prototype.hidden — never regress to `.hidden =` on SVG icons
    assert "el.iconPlay.hidden" not in html
    assert "el.iconPause.hidden" not in html
    assert 'toggleAttribute("hidden"' in html
    assert ".play-btn.is-playing #icon-play" in html
    assert ".play-btn:not(.is-playing) #icon-pause" in html
    assert 'aria-pressed="false"' in html

    # Playback & seek event wiring
    for event_name in ('"play"', '"pause"', '"ended"', '"seeked"', '"loadedmetadata"', '"input"', '"change"'):
        assert event_name in html
    assert "st.pendingSeek" in html
    assert "st.seekTarget" in html
