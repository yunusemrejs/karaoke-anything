"""Stdlib localhost HTTP server for karaoke-anything."""

from __future__ import annotations

from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
import json, re, tempfile, threading, uuid, webbrowser
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlsplit

from karaoke.lrc import lines_to_dicts, read_lrc
from karaoke.pipeline import DEFAULT_LANGUAGE, process_song
from karaoke.player import wav_duration

MAX_UPLOAD_BYTES, CHUNK_SIZE = 200 * 1024 * 1024, 64 * 1024
ALLOWED_AUDIO_EXTS = frozenset({".mp3", ".wav", ".m4a", ".ogg", ".flac"})
ALLOWED_STEMS = frozenset({"instrumental", "vocals"})
VALID_STATUSES = frozenset({"queued", "separating", "transcribing", "ready", "error"})
JOB_ID_RE = re.compile(r"^[a-f0-9]{12}$")
LANG_RE = re.compile(r"^[a-zA-Z]{2,8}(?:-[a-zA-Z]{2,8})?$")
RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
LRC_TITLE_RE = re.compile(r"^\[ti:(.+)\]\s*$", re.IGNORECASE)


@dataclass
class Job:
    id: str
    title: str
    language: str = DEFAULT_LANGUAGE
    status: str = "queued"
    progress: float = 0.0
    message: str = "Queued"
    duration: float = 0.0
    lines: list[dict[str, Any]] = field(default_factory=list)
    out_dir: Path | None = None
    has_vocals: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "title": self.title, "language": self.language, "status": self.status,
            "progress": round(float(self.progress), 4), "message": self.message, "duration": float(self.duration),
            "lines": self.lines, "has_vocals": self.has_vocals, "error": self.error,
        }


class JobStore:
    def __init__(self) -> None:
        self._lock, self._jobs, self._order = threading.Lock(), {}, []

    def add(self, job: Job) -> Job:
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
            return job

    def get(self, job_id: str) -> Job | None:
        with self._lock: return self._jobs.get(job_id)

    def snapshot(self, job_id: str) -> dict[str, Any] | None:
        with self._lock: return self._jobs[job_id].to_dict() if job_id in self._jobs else None

    def list_dicts(self) -> list[dict[str, Any]]:
        with self._lock: return [self._jobs[jid].to_dict() for jid in reversed(self._order)]

    def update(self, job_id: str, **changes: Any) -> Job | None:
        with self._lock:
            if (job := self._jobs.get(job_id)) is None: return None
            for k, v in changes.items(): setattr(job, k, v)
            return job


def _normalize_lines(lines: Any) -> list[dict[str, Any]]:
    return [] if not lines else (list(lines) if isinstance(lines[0], dict) else lines_to_dicts(lines))


def _extract_lrc_title(lrc_path: Path, fallback: str) -> str:
    try:
        for raw in lrc_path.read_text(encoding="utf-8", errors="replace").splitlines()[:16]:
            if (m := LRC_TITLE_RE.match(raw.strip())) and m.group(1).strip(): return m.group(1).strip()
    except OSError:
        pass
    return fallback


def _safe_duration(wav_path: Path, line_dicts: list[dict[str, Any]]) -> float:
    dur = float(wav_duration(wav_path)) if wav_path.is_file() else 0.0
    return dur if dur > 0 else max((float(ln.get("end", 0.0)) for ln in line_dicts), default=0.0)


def _safe_lrc_filename(title: str) -> str:
    return f"{re.sub(r'[^A-Za-z0-9 _-]+', '_', title).strip(' _-') or 'song'}.lrc"


def _parse_range(header: str, size: int) -> tuple[int, int] | None:
    if size <= 0 or not (match := RANGE_RE.match(header.strip())): return None
    start_s, end_s = match.groups()
    if not start_s and not end_s: return None
    if not start_s:
        suffix = int(end_s)
        return (max(0, size - suffix), size - 1) if suffix > 0 else None
    start, end = int(start_s), (size - 1 if not end_s else min(int(end_s), size - 1))
    return (start, end) if (start < size and start <= end) else None


def load_existing_job(store: JobStore, directory: Path) -> Job:
    out_dir = Path(directory).resolve()
    inst_path, lrc_path = out_dir / "instrumental.wav", out_dir / "song.lrc"
    if not inst_path.is_file() or not lrc_path.is_file():
        raise FileNotFoundError(f"Expected instrumental.wav and song.lrc in {out_dir}")
    line_dicts = _normalize_lines(read_lrc(lrc_path))
    return store.add(Job(
        id=uuid.uuid4().hex[:12], title=_extract_lrc_title(lrc_path, out_dir.name), status="ready", progress=1.0,
        message="Ready", duration=_safe_duration(inst_path, line_dicts), lines=line_dicts,
        out_dir=out_dir, has_vocals=(out_dir / "vocals.wav").is_file(),
    ))


def submit_audio_file(
    store: JobStore, audio_path: Path, *, language: str = DEFAULT_LANGUAGE, device: str | None = None,
    weights_dir: str | Path | None = None, out_dir: Path | None = None, asr_model: str | None = None,
    threads: int = 4, processor: Callable[..., Any] | None = None,
) -> Job:
    src_path = Path(audio_path)
    job = store.add(Job(id=uuid.uuid4().hex[:12], title=src_path.stem or "Untitled", language=language))
    run_fn = processor or process_song

    def on_progress(stage: str, progress: float, message: str) -> None:
        low = stage.lower()
        status = stage if stage in VALID_STATUSES else ("transcribing" if any(k in low for k in ("transcrib", "asr", "lyric")) else "separating")
        store.update(job.id, status=status, progress=max(0.0, min(1.0, float(progress))), message=str(message))

    def _worker() -> None:
        try:
            res = run_fn(
                src_path, out_dir, language=language, device=device, weights_dir=weights_dir,
                asr_model=asr_model, threads=threads, on_progress=on_progress,
            )
            res_dir, line_dicts = Path(res.out_dir), _normalize_lines(res.lines)
            voc = getattr(res, "vocals", None)
            has_vocals = bool(voc and Path(voc).is_file()) or (res_dir / "vocals.wav").is_file()
            dur = float(getattr(res, "duration", 0.0) or 0.0) or _safe_duration(res_dir / "instrumental.wav", line_dicts)
            store.update(
                job.id, title=getattr(res, "title", None) or job.title, status="ready", progress=1.0,
                message="Ready", duration=dur, lines=line_dicts, out_dir=res_dir, has_vocals=has_vocals, error=None,
            )
        except Exception as exc:
            store.update(job.id, status="error", message="Processing failed", error=str(exc))

    threading.Thread(target=_worker, name=f"karaoke-job-{job.id}", daemon=True).start()
    return job


class KaraokeHTTPServer(ThreadingHTTPServer):
    allow_reuse_address, daemon_threads = True, True

    def __init__(
        self, addr: tuple[str, int], *, language: str = DEFAULT_LANGUAGE, device: str | None = None,
        weights_dir: str | Path | None = None, out_dir: str | Path | None = None, asr_model: str | None = None,
        threads: int = 4, processor: Callable[..., Any] | None = None,
    ) -> None:
        self.store = JobStore()
        self.default_language, self.device, self.weights_dir = language, device, weights_dir
        self.asr_model, self.threads, self.processor = asr_model, threads, processor
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self._upload_tmpdir = tempfile.TemporaryDirectory(prefix="karaoke-ui-")
        self.upload_root = Path(self._upload_tmpdir.name)
        super().__init__(addr, KaraokeRequestHandler)

    def server_close(self) -> None:
        super().server_close()
        self._upload_tmpdir.cleanup()


class KaraokeRequestHandler(BaseHTTPRequestHandler):
    server: KaraokeHTTPServer

    def log_message(self, format: str, *args: Any) -> None: return  # noqa: A002

    def _send(self, status: int, ctype: str, body: bytes, extra: dict[str, str] | None = None, head: bool = False) -> None:
        self.send_response(status)
        for k, v in (("Content-Type", ctype), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                     ("X-Content-Type-Options", "nosniff"), *((extra or {}).items())):
            self.send_header(k, v)
        self.end_headers()
        if not head: self.wfile.write(body)

    def _json(self, status: int, payload: dict[str, Any], head: bool = False) -> None:
        self._send(status, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode("utf-8"), head=head)

    def _serve_audio(self, wav_path: Path, head: bool = False) -> None:
        size, range_hdr = wav_path.stat().st_size, self.headers.get("Range")
        if range_hdr:
            if (parsed := _parse_range(range_hdr, size)) is None:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Accept-Ranges", "bytes")
                return self.end_headers()
            start, end = parsed
            length = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            start, length = 0, size
            self.send_response(HTTPStatus.OK)
        for k, v in (("Content-Type", "audio/wav"), ("Content-Length", str(length)),
                     ("Accept-Ranges", "bytes"), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff")):
            self.send_header(k, v)
        self.end_headers()
        if head: return
        try:
            with wav_path.open("rb") as fh:
                fh.seek(start)
                rem = length
                while rem > 0 and (chunk := fh.read(min(CHUNK_SIZE, rem))):
                    self.wfile.write(chunk)
                    rem -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _handle_read(self, head: bool = False) -> None:
        path = urlsplit(self.path).path
        if path == "/":
            return self._send(HTTPStatus.OK, "text/html; charset=utf-8", resources.files("karaoke.web").joinpath("index.html").read_bytes(), head=head)
        if path == "/api/health": return self._json(HTTPStatus.OK, {"ok": True}, head=head)
        if path == "/api/jobs": return self._json(HTTPStatus.OK, {"jobs": self.server.store.list_dicts()}, head=head)
        parts = [p for p in path.split("/") if p]
        if len(parts) >= 3 and parts[:2] == ["api", "jobs"]:
            if not JOB_ID_RE.match(job_id := parts[2]): return self._json(HTTPStatus.BAD_REQUEST, {"error": "Invalid job id"}, head=head)
            if len(parts) == 3:
                snap = self.server.store.snapshot(job_id)
                return self._json(HTTPStatus.OK, snap, head=head) if snap else self._json(HTTPStatus.NOT_FOUND, {"error": "Job not found"}, head=head)
            job = self.server.store.get(job_id)
            if len(parts) == 5 and parts[3] == "audio":
                if parts[4] not in ALLOWED_STEMS: return self._json(HTTPStatus.BAD_REQUEST, {"error": "Invalid audio stem"}, head=head)
                wav = (job.out_dir / f"{parts[4]}.wav") if (job and job.out_dir) else None
                return self._serve_audio(wav, head=head) if (wav and wav.is_file()) else self._json(HTTPStatus.NOT_FOUND, {"error": "Audio stem not found"}, head=head)
            if len(parts) == 4 and parts[3] == "song.lrc":
                lrc = (job.out_dir / "song.lrc") if (job and job.out_dir) else None
                if not job or not lrc or not lrc.is_file(): return self._json(HTTPStatus.NOT_FOUND, {"error": "Lyrics file not found"}, head=head)
                return self._send(HTTPStatus.OK, "text/plain; charset=utf-8", lrc.read_bytes(), {"Content-Disposition": f'attachment; filename="{_safe_lrc_filename(job.title)}"'}, head=head)
        self._json(HTTPStatus.NOT_FOUND, {"error": "Not found"}, head=head)

    def do_GET(self) -> None: self._handle_read(head=False)
    def do_HEAD(self) -> None: self._handle_read(head=True)

    def do_POST(self) -> None:
        parsed = urlsplit(self.path)
        if parsed.path != "/api/jobs": return self._json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
        raw_name = self.headers.get("X-Filename", "")
        clean_name = "" if "\x00" in raw_name else Path(unquote(raw_name)).name
        if not clean_name or clean_name in (".", "..") or Path(clean_name).suffix.lower() not in ALLOWED_AUDIO_EXTS:
            return self._json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported or missing audio filename"})
        try: content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError: return self._json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
        if content_length <= 0: return self._json(HTTPStatus.BAD_REQUEST, {"error": "Empty audio upload"})
        if content_length > MAX_UPLOAD_BYTES: return self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "File exceeds 200 MB limit"})
        lang = parse_qs(parsed.query).get("language", [self.server.default_language])[0].strip()
        if not LANG_RE.match(lang): return self._json(HTTPStatus.BAD_REQUEST, {"error": "Invalid language code"})
        upload_id = uuid.uuid4().hex[:12]
        upload_dir = self.server.upload_root / upload_id
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest_path, written = upload_dir / clean_name, 0
        with dest_path.open("wb") as fh:
            while written < content_length and (chunk := self.rfile.read(min(CHUNK_SIZE, content_length - written))):
                written += len(chunk)
                fh.write(chunk)
        if written < content_length:
            dest_path.unlink(missing_ok=True)
            return self._json(HTTPStatus.BAD_REQUEST, {"error": "Incomplete audio upload"})
        job_out = (self.server.out_dir / f"{dest_path.stem}-{upload_id}") if self.server.out_dir else (upload_dir / "out")
        job = submit_audio_file(
            self.server.store, dest_path, language=lang, device=self.server.device, weights_dir=self.server.weights_dir,
            out_dir=job_out, asr_model=self.server.asr_model, threads=self.server.threads, processor=self.server.processor,
        )
        self._json(HTTPStatus.ACCEPTED, self.server.store.snapshot(job.id) or job.to_dict())


def create_server(
    *, host: str = "127.0.0.1", port: int = 8765, preload_dir: str | Path | None = None,
    preload_audio: str | Path | None = None, language: str = DEFAULT_LANGUAGE, device: str | None = None,
    weights_dir: str | Path | None = None, out_dir: str | Path | None = None, asr_model: str | None = None,
    threads: int = 4, processor: Callable[..., Any] | None = None,
) -> KaraokeHTTPServer:
    if host != "127.0.0.1": raise ValueError("Server must bind to 127.0.0.1 only")
    server = KaraokeHTTPServer(
        (host, port), language=language, device=device, weights_dir=weights_dir, out_dir=out_dir,
        asr_model=asr_model, threads=threads, processor=processor,
    )
    if preload_dir is not None: load_existing_job(server.store, Path(preload_dir))
    if preload_audio is not None:
        submit_audio_file(
            server.store, Path(preload_audio), language=language, device=device, weights_dir=weights_dir,
            out_dir=Path(out_dir) if out_dir is not None else None, asr_model=asr_model, threads=threads, processor=processor,
        )
    return server


def run_server(
    *, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False, preload_dir: str | Path | None = None,
    preload_audio: str | Path | None = None, language: str = DEFAULT_LANGUAGE, device: str | None = None,
    weights_dir: str | Path | None = None, out_dir: str | Path | None = None, asr_model: str | None = None,
    threads: int = 4, processor: Callable[..., Any] | None = None,
) -> None:
    server = create_server(
        host=host, port=port, preload_dir=preload_dir, preload_audio=preload_audio, language=language, device=device,
        weights_dir=weights_dir, out_dir=out_dir, asr_model=asr_model, threads=threads, processor=processor,
    )
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(url, flush=True)
    if open_browser: webbrowser.open(url)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
