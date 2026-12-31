#!/usr/bin/env python3
"""Record assets/ui-demo.gif and assets/social-preview.png from a processed karaoke folder.

Usage (after generating ./wikipedia-song-45s-karaoke with real inference):
    .venv/bin/python scripts/record_ui_demo.py ./wikipedia-song-45s-karaoke

Requires:
    - playwright Python package + Chromium (`uv pip install --python .venv/bin/python playwright && .venv/bin/playwright install chromium`)
    - ffmpeg on PATH (used to build a clean palette-optimized GIF)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading

from karaoke.server import create_server


def _require_playwright():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print(
            "Error: playwright is not installed in this environment.\n"
            "Install it once with:\n"
            "  uv pip install --python .venv/bin/python playwright\n"
            "  .venv/bin/playwright install chromium",
            file=sys.stderr,
        )
        raise SystemExit(1)
    return sync_playwright


def _webm_to_gif(webm_path: Path, gif_path: Path, *, fps: int = 18, width: int = 960) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    vf = f"fps={fps},scale={width}:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer"
    subprocess.run(
        [ffmpeg, "-y", "-i", str(webm_path), "-vf", vf, "-loop", "0", str(gif_path)],
        check=True,
    )


def record(karaoke_dir: Path, assets_dir: Path, *, duration_s: float = 10.0) -> None:
    sync_playwright = _require_playwright()
    assets_dir.mkdir(parents=True, exist_ok=True)

    server = create_server(port=0, preload_dir=karaoke_dir)
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=["--autoplay-policy=no-user-gesture-required"])

            # 1. Capture 1280x640 social preview PNG with repo title + tagline banner over live UI
            social_ctx = browser.new_context(viewport={"width": 1280, "height": 640}, device_scale_factor=1)
            page = social_ctx.new_page()
            page.goto(url, wait_until="networkidle")
            page.wait_for_selector("#view-stage:not([hidden])", timeout=10_000)
            page.click("#play-btn")
            page.wait_for_timeout(4_500)
            page.evaluate(
                """() => {
                    const banner = document.createElement('div');
                    banner.style.cssText = [
                        'position:fixed', 'top:16px', 'right:24px', 'z-index:20',
                        'padding:10px 16px', 'border-radius:8px',
                        'background:rgba(20,20,25,0.92)', 'border:1px solid #3a3a48',
                        'font-family:"SF Pro Display",system-ui,sans-serif', 'text-align:right'
                    ].join(';');
                    banner.innerHTML =
                        '<div style="font-size:18px;font-weight:700;color:#f2a93b;letter-spacing:-0.02em">karaoke-anything</div>' +
                        '<div style="font-size:12px;color:#9896a3;margin-top:2px">Turn any song file into karaoke with one command</div>';
                    document.body.appendChild(banner);
                }"""
            )
            social_path = assets_dir / "social-preview.png"
            page.screenshot(path=str(social_path))
            social_ctx.close()
            print(f"Wrote {social_path}")

            # 2. Record web UI demo GIF
            with tempfile.TemporaryDirectory(prefix="karaoke-rec-") as td:
                rec_ctx = browser.new_context(
                    viewport={"width": 1120, "height": 680},
                    record_video_dir=td,
                    record_video_size={"width": 1120, "height": 680},
                )
                rpage = rec_ctx.new_page()
                rpage.goto(url, wait_until="networkidle")
                rpage.wait_for_selector("#view-stage:not([hidden])", timeout=10_000)
                rpage.click("#play-btn")
                rpage.wait_for_timeout(int(duration_s * 500))
                # Gently demonstrate the "Bring vocals back" slider halfway through
                rpage.locator("#vocals-slider").fill("45")
                rpage.locator("#vocals-slider").dispatch_event("input")
                rpage.wait_for_timeout(int(duration_s * 500))
                video_path = Path(rpage.video.path())
                rec_ctx.close()
                gif_path = assets_dir / "ui-demo.gif"
                _webm_to_gif(video_path, gif_path)
                print(f"Wrote {gif_path}")

            browser.close()
    finally:
        server.shutdown()
        server.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Record ui-demo.gif and social-preview.png from a karaoke folder.")
    parser.add_argument("karaoke_dir", type=Path, help="Processed karaoke folder (instrumental.wav + song.lrc)")
    parser.add_argument("--assets-dir", type=Path, default=Path("assets"), help="Output assets directory")
    parser.add_argument("--duration", type=float, default=10.0, help="Recording length in seconds (default: 10)")
    args = parser.parse_args()
    record(args.karaoke_dir, args.assets_dir, duration_s=args.duration)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
