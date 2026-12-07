"""Download a video with yt-dlp.

Only video you own or have permission to use should be downloaded; the GUI asks
the user to confirm that before calling this.

Since late 2025 yt-dlp needs the ``yt-dlp-ejs`` package plus a JavaScript
runtime (Deno) to fully support YouTube. Both come from pip
(``yt-dlp[default]`` and ``deno``), so the app can install them after asking.
We download a single video-only stream so ffmpeg is not needed for merging.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REQUIRED_PACKAGES = ["yt-dlp[default]", "deno"]


class Cancelled(Exception):
    pass


@dataclass
class DownloadResult:
    path: Path
    title: str
    width: int | None
    height: int | None
    fps: float | None
    duration: float | None


def _deno_path() -> str | None:
    try:
        import deno  # type: ignore

        return deno.find_deno_bin()
    except Exception:
        return shutil.which("deno")


def format_selector(max_height: int) -> str:
    # Prefer mp4/h264 video-only (OpenCV decodes it everywhere), then any
    # video-only stream, then a pre-merged file.
    h = f"[height<={max_height}]" if max_height else ""
    return f"bv*{h}[ext=mp4][vcodec^=avc1]/bv*{h}[ext=mp4]/bv*{h}/b{h}/b"


def download_video(
    url: str,
    out_dir: Path,
    max_height: int = 1080,
    progress: Callable[[float, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> DownloadResult:
    import yt_dlp  # imported lazily: installed on demand

    out_dir.mkdir(parents=True, exist_ok=True)

    def hook(d: dict) -> None:
        if is_cancelled and is_cancelled():
            raise Cancelled()
        if not progress:
            return
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            speed = d.get("speed") or 0
            frac = done / total if total else 0.0
            progress(frac, f"Downloading… {done / 1e6:.1f} / {total / 1e6:.1f} MB at {speed / 1e6:.1f} MB/s")
        elif d.get("status") == "finished":
            progress(1.0, "Download finished")

    opts: dict = {
        "format": format_selector(max_height),
        # ASCII-only name: OpenCV on Windows cannot open non-ASCII paths.
        "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
        "windowsfilenames": True,
        "noplaylist": True,
        "progress_hooks": [hook],
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    deno_bin = _deno_path()
    if deno_bin:
        opts["js_runtimes"] = {"deno": {"path": deno_bin}}
        # Make sure child processes can find it too.
        os.environ["PATH"] = str(Path(deno_bin).parent) + os.pathsep + os.environ.get("PATH", "")

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info.get("_type") == "playlist" and info.get("entries"):
            info = next(e for e in info["entries"] if e)
        req = (info.get("requested_downloads") or [{}])[0]
        path = Path(req.get("filepath") or ydl.prepare_filename(info))

    return DownloadResult(
        path=path,
        title=info.get("title") or path.stem,
        width=info.get("width"),
        height=info.get("height"),
        fps=info.get("fps"),
        duration=info.get("duration"),
    )
