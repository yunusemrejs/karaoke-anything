"""Core audio pipeline: vocal separation, ASR transcription, and lyric line grouping."""

from __future__ import annotations

import gc
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from karaoke.lrc import LyricLine, LyricWord, write_lrc

DEFAULT_STEM_MODEL = "v1-Small"
DEFAULT_ASR_MODEL = "en-es-it-pt"
DEFAULT_LANGUAGE = "en"

_WEIGHT_SENTINEL = "stem-fission-v1-Small-encoder-da2aaa09.pt"
_SENTENCE_END_CHARS = frozenset(".!?…;")

LANGUAGE_MODEL_MAP: dict[str, str] = {
    lang: pack
    for pack, langs in (
        ("en-es-it-pt", ("en", "es", "it", "pt")), ("fr-de", ("fr", "de")),
        ("en-ru-uk", ("ru", "uk")), ("tr-az", ("tr", "az")),
        ("pl-cs-sk", ("pl", "cs", "sk")), ("id-ms", ("id", "ms")),
        ("hi-mr-ur", ("hi", "mr", "ur")), ("nl-sv-no-da-is-af", ("nl", "sv", "no", "da", "is", "af")),
        ("hu-fi-et", ("hu", "fi", "et")), ("ro-sq", ("ro", "sq")),
        ("th-lo", ("th", "lo")),
        ("ja", ("ja",)), ("ko", ("ko",)), ("zh", ("zh",)), ("ar", ("ar",)),
        ("he", ("he",)), ("el", ("el",)), ("vi", ("vi",)),
    )
    for lang in langs
}

ProgressCallback = Callable[[str, float, str], None]


@dataclass(frozen=True)
class KaraokeResult:
    """Outputs of processing a single song into a karaoke package."""

    out_dir: Path
    instrumental: Path
    vocals: Path
    lrc: Path
    title: str
    duration: float
    lines: tuple[LyricLine, ...]


def _emit(on_progress: ProgressCallback | None, stage: str, pct: float, msg: str) -> None:
    if on_progress is not None:
        on_progress(stage, pct, msg)


def resolve_device(device: str | None = None) -> str:
    """Resolve compute device: explicit > KARAOKE_DEVICE > mps > cuda > cpu."""
    for candidate in (device, os.environ.get("KARAOKE_DEVICE")):
        if candidate is not None:
            cleaned = candidate.strip()
            if cleaned and cleaned.lower() != "auto":
                return cleaned.lower()

    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def resolve_weights_dir(weights_dir: str | Path | None = None) -> Path | None:
    """Resolve local stem-fission weights directory, or None to use torch.hub cache."""
    if weights_dir is not None and str(weights_dir).strip():
        return Path(weights_dir).expanduser()

    env_dir = os.environ.get("KARAOKE_WEIGHTS_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir).expanduser()

    cwd_weights = Path.cwd() / "weights"
    if (cwd_weights / _WEIGHT_SENTINEL).is_file():
        return cwd_weights

    parents = Path(__file__).resolve().parents
    if len(parents) > 2:
        repo_weights = parents[2] / "weights"
        if (repo_weights / _WEIGHT_SENTINEL).is_file():
            return repo_weights

    return None


def resolve_asr_model(language: str = DEFAULT_LANGUAGE, asr_model: str | None = None) -> str:
    """Resolve TinyASR model pack from explicit override or ISO language code."""
    if asr_model is not None and asr_model.strip():
        return asr_model.strip()
    base = language.strip().lower().replace("_", "-").split("-")[0]
    return LANGUAGE_MODEL_MAP.get(base, DEFAULT_ASR_MODEL)


def default_output_dir(audio_path: Path) -> Path:
    """Return default `<cwd>/<stem>-karaoke` output directory for an audio file."""
    return Path.cwd() / f"{Path(audio_path).stem}-karaoke"


def separate_vocals(
    audio_path: Path,
    out_dir: Path,
    *,
    device: str | None = None,
    weights_dir: str | Path | None = None,
    model_name: str = DEFAULT_STEM_MODEL,
    on_progress: ProgressCallback | None = None,
) -> tuple[Path, Path, float]:
    """Separate vocals and derive instrumental stem, writing both WAVs to `out_dir`."""
    audio_path = Path(audio_path)
    out_dir = Path(out_dir)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    resolved_device = resolve_device(device)
    resolved_weights_dir = resolve_weights_dir(weights_dir)
    _emit(on_progress, "separating", 0.05, f"Loading stem model ({model_name}) on {resolved_device}")

    import torch
    from stem_fission import StemSeparator, load_audio, save_wav

    separator = waveform = stems = vocals = mixture = instrumental = None
    try:
        separator = StemSeparator.from_pretrained(
            model_name,
            stems=["vocals"],
            device=resolved_device,
            weights_dir=resolved_weights_dir,
        )
        _emit(on_progress, "separating", 0.25, f"Loading audio {audio_path.name}")
        waveform, sr = load_audio(audio_path)
        if sr <= 0:
            raise ValueError(f"Invalid audio sample rate: {sr}")
        if waveform.ndim != 2 or waveform.shape[1] == 0:
            raise ValueError(f"Expected non-empty 2D waveform, got shape {tuple(waveform.shape)}")
        duration = float(waveform.shape[1]) / float(sr)

        _emit(on_progress, "separating", 0.35, "Separating vocals")
        stems = separator.separate(waveform, sr)
        vocals = stems["vocals"].to("cpu", torch.float32)
        wf_cpu = waveform.to("cpu", torch.float32)
        if wf_cpu.shape[0] == 1:
            mixture = wf_cpu.expand(2, -1)
        elif wf_cpu.shape[0] == 2:
            mixture = wf_cpu
        else:
            mixture = wf_cpu.mean(dim=0, keepdim=True).expand(2, -1)
        n_samples = min(mixture.shape[1], vocals.shape[1])
        vocals = vocals[:, :n_samples]
        instrumental = torch.sub(mixture[:, :n_samples], vocals).clamp_(-1.0, 1.0)

        out_dir.mkdir(parents=True, exist_ok=True)
        instrumental_path = out_dir / "instrumental.wav"
        vocals_path = out_dir / "vocals.wav"
        _emit(on_progress, "separating", 0.90, "Writing stems")
        save_wav(instrumental_path, instrumental, sr)
        save_wav(vocals_path, vocals, sr)
        _emit(on_progress, "separating", 1.0, "Vocal separation complete")
        return instrumental_path, vocals_path, duration
    finally:
        del separator, waveform, stems, vocals, mixture, instrumental
        gc.collect()
        if resolved_device.startswith("mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif resolved_device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _to_lyric_word(raw: object) -> LyricWord | None:
    text = str(getattr(raw, "text", "")).strip()
    if not text:
        return None
    raw_start = float(getattr(raw, "start", 0.0))
    raw_end = float(getattr(raw, "end", raw_start))
    if not (math.isfinite(raw_start) and math.isfinite(raw_end)):
        raise ValueError(f"Non-finite timestamp for token {text!r}: ({raw_start}, {raw_end})")
    start = max(0.0, raw_start)
    end = max(start, raw_end)
    return LyricWord(text=text, start=start, end=end, join=bool(getattr(raw, "join", False)))


def group_words_into_lines(
    items: Sequence[object],
    *,
    max_pause: float = 0.8,
    max_chars: int = 48,
    max_words: int = 12,
) -> list[LyricLine]:
    """Group piece-like or flat word-like tokens into timed karaoke lyric lines in single-pass O(N)."""
    if max_pause < 0:
        raise ValueError(f"max_pause must be >= 0, got {max_pause}")
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars}")
    if max_words < 1:
        raise ValueError(f"max_words must be >= 1, got {max_words}")

    lines: list[LyricLine] = []
    current: list[LyricWord] = []
    line_chars = 0
    word_count = 0
    line_end = 0.0
    comma_threshold = int(max_chars * 0.65)
    sentence_end_chars = _SENTENCE_END_CHARS

    def flush() -> None:
        nonlocal line_chars, word_count, line_end
        if not current:
            return
        lines.append(LyricLine(start=current[0].start, end=line_end, words=tuple(current)))
        current.clear()
        line_chars = word_count = 0
        line_end = 0.0

    def push(raw: object) -> None:
        nonlocal line_chars, word_count, line_end
        word = _to_lyric_word(raw)
        if word is None:
            return

        if current and not word.join:
            if (
                word.start - current[-1].end > max_pause
                or line_chars + 1 + len(word.text) > max_chars
                or word_count >= max_words
            ):
                flush()

        if not current:
            line_chars = len(word.text)
            word_count = 1
            line_end = word.end
        else:
            line_chars += (0 if word.join else 1) + len(word.text)
            if not word.join:
                word_count += 1
            if word.end > line_end:
                line_end = word.end
        current.append(word)

        last_char = word.text[-1]
        if last_char in sentence_end_chars or (last_char == "," and line_chars >= comma_threshold):
            flush()

    for item in items:
        piece_words = getattr(item, "words", None)
        if piece_words is not None:
            flush()
            for raw in piece_words:
                push(raw)
            flush()
        else:
            push(item)
    flush()
    return lines


def transcribe_vocals(
    vocals_path: Path,
    *,
    language: str = DEFAULT_LANGUAGE,
    asr_model: str | None = None,
    threads: int = 4,
    on_progress: ProgressCallback | None = None,
) -> list[LyricLine]:
    """Transcribe a vocals WAV file with TinyASR and group words into lyric lines."""
    vocals_path = Path(vocals_path)
    if not vocals_path.is_file():
        raise FileNotFoundError(f"Vocals file not found: {vocals_path}")

    pack = resolve_asr_model(language, asr_model)
    _emit(on_progress, "transcribing", 0.10, f"Loading ASR model ({pack})")

    from tinyasr import Model

    model = res = None
    try:
        model = Model(pack, threads=threads)
        _emit(on_progress, "transcribing", 0.35, f"Transcribing vocals ({language})")
        res = model.transcribe(vocals_path, language=language)
        _emit(on_progress, "transcribing", 0.90, "Grouping lyrics into lines")
        lines = group_words_into_lines(res.pieces)
        _emit(on_progress, "transcribing", 1.0, f"Transcribed {len(lines)} lyric lines")
        return lines
    finally:
        del model, res
        gc.collect()


def process_song(
    audio_path: Path,
    out_dir: Path | None = None,
    *,
    language: str = DEFAULT_LANGUAGE,
    device: str | None = None,
    weights_dir: str | Path | None = None,
    asr_model: str | None = None,
    threads: int = 4,
    on_progress: ProgressCallback | None = None,
) -> KaraokeResult:
    """Run full vocal separation, ASR transcription, and LRC generation for a song."""
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    target_dir = Path(out_dir) if out_dir is not None else default_output_dir(audio_path)
    title = audio_path.stem

    def sep_progress(stage: str, pct: float, msg: str) -> None:
        _emit(on_progress, stage, 0.65 * max(0.0, min(1.0, pct)), msg)

    def asr_progress(stage: str, pct: float, msg: str) -> None:
        _emit(on_progress, stage, 0.65 + 0.30 * max(0.0, min(1.0, pct)), msg)

    instrumental, vocals, duration = separate_vocals(
        audio_path, target_dir, device=device, weights_dir=weights_dir, on_progress=sep_progress
    )
    lines = transcribe_vocals(
        vocals, language=language, asr_model=asr_model, threads=threads, on_progress=asr_progress
    )
    _emit(on_progress, "transcribing", 0.98, "Writing song.lrc")
    lrc_path = write_lrc(target_dir / "song.lrc", lines, title=title, enhanced=True)

    return KaraokeResult(
        out_dir=target_dir,
        instrumental=instrumental,
        vocals=vocals,
        lrc=lrc_path,
        title=title,
        duration=duration,
        lines=tuple(lines),
    )
