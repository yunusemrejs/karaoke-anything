# karaoke-anything

Turn any song file into local karaoke — separated instrumental, word-timed lyrics, terminal player, and web stage — in one command.

![karaoke-anything web UI playing Wikipedia song with word-by-word synced lyrics](assets/ui-demo.gif)

## 30-second quickstart

```bash
# Install into the existing Python 3.12 environment
uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e .

# 1. Generate instrumental.wav, vocals.wav, and song.lrc into ./<song>-karaoke/
.venv/bin/karaoke fixtures/wikipedia-song-45s.mp3

# 2. Or process and sing right in the terminal
.venv/bin/karaoke fixtures/wikipedia-song-45s.mp3 --play

# 3. Or open the local web UI (drag & drop, word-by-word fill, vocal mix slider)
.venv/bin/karaoke ui
```

Replaying an already-processed karaoke directory skips inference completely:

```bash
.venv/bin/karaoke --play ./wikipedia-song-45s-karaoke/
.venv/bin/karaoke ui ./wikipedia-song-45s-karaoke/
```

## CLI reference

```text
karaoke <song.mp3|wav|m4a|ogg|flac> [options]
karaoke ui [song_or_karaoke_dir] [options]
```

| Flag | Default | Description |
| --- | --- | --- |
| `-o, --out DIR` | `./<song-stem>-karaoke/` | Output directory for `instrumental.wav`, `vocals.wav`, and `song.lrc` |
| `--play` | off | Play `instrumental.wav` (`afplay` / `ffplay`) with synced terminal lyrics |
| `--ui` | off | Launch the `127.0.0.1` web UI (with optional preloaded song or folder) |
| `-l, --language CODE` | `en` | TinyASR language code (`en`, `es`, `it`, `pt`, `fr`, `de`, `tr`, `ja`, ...) |
| `--asr-model PACK` | auto | Override TinyASR model pack (default `en-es-it-pt` for English) |
| `--device DEV` | `auto` | Stem separation device: `mps` (when available), `cuda`, or `cpu` (`KARAOKE_DEVICE`) |
| `--weights-dir DIR` | `./weights` | Local `stem-fission` weights directory (`KARAOKE_WEIGHTS_DIR`; falls back to torch hub cache) |
| `--threads N` | `4` | CPU threads for TinyASR |
| `--port PORT` | `8765` | Localhost port for the web UI (`127.0.0.1` only) |
| `--no-browser` | off | Do not automatically open a browser tab |
| `-V, --version` | — | Print package version and exit |

## Terminal player (`--play`)

![karaoke --play terminal player streaming synced lyrics](assets/play-demo.gif)

Controls during playback: `Space` pauses/resumes, `q` or `Ctrl+C` exits and restores your terminal state cleanly.

## How it works

A two-model local pipeline with zero cloud calls after weights are cached:

```mermaid
flowchart LR
    A[song.mp3 / wav / m4a] --> B[stem-fission v1-Small<br/>MPS / CPU]
    B --> C[vocals.wav]
    B --> D["instrumental.wav<br/>(mixture − vocals)"]
    C --> E[TinyASR en-es-it-pt<br/>word timestamps]
    E --> F[Line grouping +<br/>Enhanced song.lrc]
    D --> G[--play terminal /<br/>127.0.0.1 Web UI]
    C --> G
    F --> G
```

1. **Vocal separation (`facebook/stem-fission`, `v1-Small`)** separates `vocals` (`[2, samples]`) and computes `instrumental = clamp(mixture - vocals, -1, 1)`. Using direct subtraction preserves backing ambience and guarantees that sliding **"Bring vocals back"** to `100%` in the web UI reconstructs the original mix without phase gaps.
2. **Word-level transcription (`TelegramMessenger/TinyASR`)** runs on the isolated `vocals.wav` using the `en-es-it-pt` pack (`~32 MB`, cached on first run) with `language="en"` by default. TinyASR returns word-level timestamps directly (`Word(text, start, end, join)`), so no separate forced aligner is needed.
3. **Lyric grouping & Enhanced LRC (`song.lrc`)** groups words into singable lines by VAD piece boundaries, pauses `> 0.8 s`, terminal punctuation, and line length, then writes standard `[mm:ss.xx]` line tags with `<mm:ss.xx>` enhanced word tags (stripping `<...>` yields plain LRC compatible with standard players).
4. **Web UI (`src/karaoke/web/index.html`)** is a single self-contained HTML/CSS/JS file served by Python's stdlib `http.server` bound strictly to `127.0.0.1`. No build step, no frontend framework.

## Apple Silicon & memory notes

- `stem-fission`'s own CLI defaults to CUDA or CPU. `karaoke-anything` explicitly selects `mps` whenever `torch.backends.mps.is_available()` is true (override with `--device cpu` or `KARAOKE_DEVICE=cpu`).
- Built for 16 GB unified memory machines: uses `v1-Small`, runs separation first, explicitly frees the model/tensors and calls `torch.mps.empty_cache()` before loading TinyASR.
- Local weights in `./weights/` (`stem-fission-v1-Small-encoder-da2aaa09.pt`, `stem-fission-v1-Small-separator-967e9642.pt`) are picked up automatically without re-downloading.
- See [Performance](#performance) below for measured timings on Apple M1 Pro (16 GB) and unified-memory notes.

## Performance

Measured on **Apple M1 Pro, 16 GB unified memory** (macOS, `stem-fission` `v1-Small`, TinyASR `en-es-it-pt`):

| Run | Clip | Device | Real time | Notes |
| --- | --- | --- | --- | --- |
| CLI | 25 s | CPU | ~550 s (`user 232.46 s`, `sys 335.92 s`) | Stem separation ~548 s, TinyASR + LRC ~2 s; concurrent host load / memory contention |
| Web UI upload | 25 s (same clip) | CPU | ~159 s (`158.8 s`) | Run ~3 min later when contention was lower |
| End-to-end | 45 s fixture | MPS | ~27 min (`27m 4s`; `user 4.88 s`, `sys 206.2 s`) | Heavy swapping under a concurrent GPU benchmark on 16 GB unified memory |

<!-- Idle-machine MPS measurement: replace once measured on an idle host -->
- `MPS 25 s clip: PENDING`

Separating code-/log-verified facts from likely host-side causes:

- **Verified (code & logs — pipeline parity):** CLI and Web UI execute the exact same `process_song()` pipeline (`v1-Small`, `torch.inference_mode()`, single model load, identical 8 PyTorch CPU threads / 4 TinyASR threads, byte-for-byte identical `song.lrc` output). Over 99% of runtime is spent inside `stem-fission` vocal separation; TinyASR takes ~2 s.
- **Verified (code — MPS memory pressure):** `stem-fission` defaults to `float32` on MPS (~1.77 GB weights, with a ~2× unified-memory spike during the `cpu -> mps` weight load) and processes audio in 8 s chunks (8 chunks for 25 s, 13 chunks for 45 s), which interacts badly with 16 GB unified RAM when another GPU- or memory-heavy job is running.
- **Likely cause (hypothesis, not retroactively provable without system load traces):** The 550 s vs. 159 s CLI/Web UI gap reflects host-side memory/CPU contention during the CLI window (evidenced by `sys 335.92 s > user 232.46 s` and ~0.42 effective user cores) plus a warm OS page cache for the 1.77 GB weight files, rather than any speed advantage in the Web UI code.

## Honest limitations

- **Sung vocals are harder than speech.** TinyASR is a compact speech recognizer, not a dedicated singing-voice ASR model. Heavy vibrato, harmonies, reverb, or dense backing bleed can cause misheard words or dropped syllables.
- **English default uses a multilingual pack.** TinyASR has no English-only checkpoint; `en-es-it-pt` is used with `language="en"` and downloads ~32 MB into the user cache on first run.
- **Word timing precision** comes directly from TinyASR's word spans and works well on clear vocals, though held notes (melisma) can end earlier than the sung sustain.
- **Audio playback in `--play`** uses `afplay` on macOS (or `ffplay` if installed).

## Testing

```bash
# Fast unit tests (LRC writer/parser, word grouping, HTTP server, CLI — no inference)
.venv/bin/pytest

# End-to-end test on the 45s CC fixture (runs stem-fission + TinyASR)
.venv/bin/pytest -m slow
```

## Credits & licenses

- **Demo song:** *"Wikipedia song"* by Yotcmdr, sourced from [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Wikipedia_song.ogg), licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0).
- **This repository:** [MIT License](LICENSE).
- **Dependencies:**
  - `stem-fission` (`facebook/stem-fission`): MIT License.
  - `TinyASR` model checkpoints (`TelegramMessenger/TinyASR`): Apache-2.0 License.
  - `tinyasr` Python binding (`0.3.0`): **GPL-3.0-or-later** — note this if redistributing bundled binaries or packages together with `tinyasr`.
