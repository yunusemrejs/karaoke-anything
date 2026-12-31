"""Command-line interface for karaoke-anything."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from karaoke import __version__
from karaoke.pipeline import DEFAULT_LANGUAGE, process_song
from karaoke.player import play_karaoke
from karaoke.server import run_server


def _is_karaoke_dir(path: Path) -> bool:
    return path.is_dir() and (path / "instrumental.wav").is_file() and (path / "song.lrc").is_file()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="karaoke",
        description="Turn any song file (mp3/wav/m4a/ogg/flac) into karaoke with one command.",
        epilog=(
            "Examples:\n"
            "  karaoke song.mp3                 Separate vocals & write ./song-karaoke/\n"
            "  karaoke song.mp3 --play          Process and play synced lyrics in terminal\n"
            "  karaoke song.mp3 --ui            Process and open the local web karaoke UI\n"
            "  karaoke ui                       Open the drag-and-drop web UI\n"
            "  karaoke ui ./song-karaoke/       Open an existing karaoke folder in the UI\n"
            "  karaoke --play ./song-karaoke/   Replay an existing karaoke folder in terminal"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "target",
        nargs="?",
        help="Audio file, existing karaoke folder, or 'ui' to launch the web interface",
    )
    parser.add_argument(
        "ui_target",
        nargs="?",
        help="Optional audio file or existing karaoke folder when using 'karaoke ui [PATH]'",
    )
    parser.add_argument("-o", "--out", type=Path, help="Output directory (default: ./<song-stem>-karaoke/)")
    parser.add_argument("--play", action="store_true", help="Play instrumental with synced terminal lyrics")
    parser.add_argument("--ui", action="store_true", help="Open the local web karaoke UI")
    parser.add_argument(
        "-l", "--language", default=DEFAULT_LANGUAGE,
        help=f"Lyric language code for TinyASR (default: {DEFAULT_LANGUAGE})",
    )
    parser.add_argument("--asr-model", help="Override TinyASR model pack (default: auto from --language)")
    parser.add_argument(
        "--device",
        help="Compute device for stem separation: auto, mps, cuda, cpu (env: KARAOKE_DEVICE)",
    )
    parser.add_argument(
        "--weights-dir", type=Path,
        help="Directory holding stem-fission weights (env: KARAOKE_WEIGHTS_DIR; default: ./weights)",
    )
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for TinyASR (default: 4)")
    parser.add_argument("--port", type=int, default=8765, help="Localhost port for web UI (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Start web UI without opening a browser tab")
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _cli_progress(stage: str, pct: float, msg: str) -> None:
    print(f"[{int(pct * 100):3d}%] {stage}: {msg}", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.target is None and not args.ui:
        parser.print_help(sys.stderr)
        return 2

    if args.target == "ui" or args.ui:
        raw_path = args.ui_target if args.target == "ui" else args.target
        preload_dir: Path | None = None
        preload_audio: Path | None = None
        if raw_path is not None:
            p = Path(raw_path)
            if _is_karaoke_dir(p):
                preload_dir = p
            elif p.is_file():
                preload_audio = p
            else:
                print(f"Error: path not found or not a karaoke folder: {p}", file=sys.stderr)
                return 1
        run_server(
            port=args.port,
            open_browser=not args.no_browser,
            preload_dir=preload_dir,
            preload_audio=preload_audio,
            language=args.language,
            device=args.device,
            weights_dir=args.weights_dir,
            out_dir=args.out,
            asr_model=args.asr_model,
            threads=args.threads,
        )
        return 0

    target = Path(args.target)
    if _is_karaoke_dir(target):
        if args.play:
            return play_karaoke(target / "instrumental.wav", target / "song.lrc", title=target.name.removesuffix("-karaoke"))
        print(f"Karaoke folder ready: {target} (pass --play or --ui)", file=sys.stderr)
        return 0

    if not target.is_file():
        print(f"Error: file not found: {target}", file=sys.stderr)
        return 1

    result = process_song(
        target,
        args.out,
        language=args.language,
        device=args.device,
        weights_dir=args.weights_dir,
        asr_model=args.asr_model,
        threads=args.threads,
        on_progress=_cli_progress,
    )
    print(f"instrumental: {result.instrumental}")
    print(f"vocals:       {result.vocals}")
    print(f"lyrics:       {result.lrc}")

    if args.play:
        return play_karaoke(result.instrumental, result.lrc, title=result.title, duration=result.duration)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
