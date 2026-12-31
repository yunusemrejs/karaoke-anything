#!/usr/bin/env python3
"""Record assets/ui-demo.gif and assets/social-preview.png from a processed karaoke folder.

Usage (after generating ./wikipedia-song-45s-karaoke with real inference):
    .venv/bin/python scripts/record_ui_demo.py ./wikipedia-song-45s-karaoke
    .venv/bin/python scripts/record_ui_demo.py ./wikipedia-song-45s-karaoke --social-only

Requires:
    - playwright Python package + Chromium (`uv pip install --python .venv/bin/python playwright && .venv/bin/playwright install chromium`)
    - ffmpeg on PATH (used to build a clean palette-optimized GIF; not required with --social-only)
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

SOCIAL_VIEWPORT = {"width": 1280, "height": 640}

_SOCIAL_BANNER_JS = """() => {
    const style = document.createElement('style');
    style.id = 'social-preview-style';
    style.textContent = `
        html, body {
            height: 100vh !important;
            max-height: 100vh !important;
            overflow: hidden !important;
        }
        body {
            display: flex !important;
            flex-direction: column !important;
        }
        body > header.topbar {
            flex: 0 0 auto !important;
        }
        body > main.workspace {
            flex: 1 1 0 !important;
            min-height: 0 !important;
            display: flex !important;
            flex-direction: column !important;
        }
        #view-stage {
            flex: 1 1 0 !important;
            height: auto !important;
            min-height: 0 !important;
        }
        #lyrics-stage {
            min-height: 0 !important;
            padding-top: 64px !important;
            padding-bottom: 88px !important;
        }
        #social-preview-banner {
            flex: 0 0 auto;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 24px;
            padding: 22px 40px 20px;
            background:
                radial-gradient(ellipse 52% 140% at 16% 0%, rgba(242, 169, 59, 0.14), transparent 72%),
                linear-gradient(180deg, #131319 0%, #0e0e13 100%);
            border-bottom: 1px solid #262630;
            font-family: "SF Pro Display", "Segoe UI", system-ui, -apple-system, sans-serif;
        }
        #social-preview-copy {
            min-width: 0;
        }
        #social-preview-title {
            font-size: 32px;
            font-weight: 700;
            line-height: 1.08;
            letter-spacing: -0.03em;
            color: #f2a93b;
        }
        #social-preview-tagline {
            margin-top: 6px;
            font-size: 15px;
            font-weight: 450;
            line-height: 1.3;
            letter-spacing: -0.005em;
            color: #c9c7d2;
        }
        #social-preview-cmd {
            flex-shrink: 0;
            padding: 10px 16px;
            border-radius: 8px;
            background: #16161d;
            border: 1px solid #3a3a48;
            font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
            font-size: 14px;
            font-weight: 500;
            line-height: 1;
            color: #f3f1ec;
            white-space: nowrap;
        }
        #social-preview-cmd .prompt {
            color: #f2a93b;
            margin-right: 6px;
        }
    `;
    document.head.appendChild(style);

    const banner = document.createElement('div');
    banner.id = 'social-preview-banner';
    banner.innerHTML =
        '<div id="social-preview-copy">' +
            '<div id="social-preview-title">karaoke-anything</div>' +
            '<div id="social-preview-tagline">Turn any song file into karaoke with one command</div>' +
        '</div>' +
        '<div id="social-preview-cmd"><span class="prompt">$</span>karaoke song.mp3</div>';
    document.body.prepend(banner);
}"""

_SOCIAL_OVERLAP_CHECK_JS = """() => {
    const eps = 0.5, vw = window.innerWidth, vh = window.innerHeight, violations = [];
    const overlaps = (a, b) =>
        a.left < b.right - eps && a.right > b.left + eps && a.top < b.bottom - eps && a.bottom > b.top + eps;
    const rectOf = (sel) => {
        const node = document.querySelector(sel);
        if (!node || node.hasAttribute('hidden')) return null;
        const cs = window.getComputedStyle(node);
        if (cs.display === 'none' || cs.visibility === 'hidden') return null;
        const r = node.getBoundingClientRect();
        return r.width > 0 && r.height > 0 ? r : null;
    };
    const inViewport = (sel, r) => {
        if (r.left < -1 || r.top < -1 || r.right > vw + 1 || r.bottom > vh + 1)
            violations.push(`${sel} exceeds ${vw}x${vh} viewport`);
    };

    const bands = ['#social-preview-banner', 'header.topbar', '#lyrics-stage', '.deck'];
    const rects = {};
    for (const sel of [...bands, '#stage-actions', '#play-btn']) {
        const r = rectOf(sel);
        if (!r) violations.push(`Required element missing or hidden: ${sel}`);
        else { rects[sel] = r; inViewport(sel, r); }
    }

    const banner = rects['#social-preview-banner'];
    if (banner) {
        for (const sel of ['header.topbar', '#lyrics-stage', '.deck']) {
            if (rects[sel] && overlaps(banner, rects[sel]))
                violations.push(`#social-preview-banner overlaps ${sel}`);
        }
    }

    for (const [a, b] of [['#social-preview-copy', '#social-preview-cmd'], ['#topbar-title', '#stage-actions']]) {
        const ra = rectOf(a), rb = rectOf(b);
        if (ra && rb && overlaps(ra, rb)) violations.push(`${a} overlaps ${b}`);
    }

    const stage = rects['#lyrics-stage'];
    const active = rectOf('#lyrics-list .line.is-active');
    if (stage && active && !overlaps(active, stage)) violations.push('Active lyric line is outside #lyrics-stage');

    const playBtn = document.getElementById('play-btn');
    if (!playBtn || !playBtn.classList.contains('is-playing'))
        violations.push('#play-btn is not showing playing/pause state');

    return violations;
}"""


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


def _assert_social_layout(page) -> None:
    """Verify the social preview banner has zero overlap with UI controls and shows playing state."""
    violations = page.evaluate(_SOCIAL_OVERLAP_CHECK_JS)
    if violations:
        details = "\n  - ".join(violations)
        raise RuntimeError(f"Social preview layout overlap/bounds check failed:\n  - {details}")


def _capture_social_preview(browser, url: str, social_path: Path, *, delay_ms: int = 4_500) -> None:
    social_ctx = browser.new_context(viewport=SOCIAL_VIEWPORT, device_scale_factor=1)
    try:
        page = social_ctx.new_page()
        page.goto(url, wait_until="networkidle")
        page.wait_for_selector("#view-stage:not([hidden])", timeout=10_000)
        # Inject the dedicated top hero strip in document flow before starting playback
        # so the stage layout, lyric centering, and visualizer canvas size cleanly to 1280x640.
        page.evaluate(_SOCIAL_BANNER_JS)
        page.click("#play-btn")
        page.wait_for_timeout(delay_ms)
        page.evaluate(
            """() => new Promise((resolve) => {
                const active = document.querySelector('#lyrics-list .line.is-active');
                if (active) active.scrollIntoView({ block: 'center', behavior: 'instant' });
                requestAnimationFrame(() => requestAnimationFrame(resolve));
            })"""
        )
        _assert_social_layout(page)
        page.screenshot(path=str(social_path))
    finally:
        social_ctx.close()
    print(f"Wrote {social_path}")


def _record_demo_gif(browser, url: str, gif_path: Path, *, duration_s: float = 10.0) -> None:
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
        _webm_to_gif(video_path, gif_path)
    print(f"Wrote {gif_path}")


def record(
    karaoke_dir: Path,
    assets_dir: Path,
    *,
    duration_s: float = 10.0,
    social_only: bool = False,
) -> None:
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
            try:
                _capture_social_preview(browser, url, assets_dir / "social-preview.png")
                if not social_only:
                    _record_demo_gif(browser, url, assets_dir / "ui-demo.gif", duration_s=duration_s)
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Record ui-demo.gif and social-preview.png from a karaoke folder.")
    parser.add_argument("karaoke_dir", type=Path, help="Processed karaoke folder (instrumental.wav + song.lrc)")
    parser.add_argument("--assets-dir", type=Path, default=Path("assets"), help="Output assets directory")
    parser.add_argument("--duration", type=float, default=10.0, help="Recording length in seconds (default: 10)")
    parser.add_argument(
        "--social-only",
        action="store_true",
        help="Capture only assets/social-preview.png at 1280x640 without recording ui-demo.gif",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    record(args.karaoke_dir, args.assets_dir, duration_s=args.duration, social_only=args.social_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
