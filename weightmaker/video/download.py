"""Download a video with yt-dlp.

Only video you own or have permission to use should be downloaded; the GUI asks
the user to confirm that before calling this.

Since late 2025 yt-dlp needs the ``yt-dlp-ejs`` package plus a JavaScript
runtime (Deno) to fully support YouTube. Both come from pip
(``yt-dlp[default]`` and ``deno``), so the app can install them after asking.
We download a single video-only stream (frames need no audio), so nothing has
to be merged.

YouTube only serves H.264 (avc1) up to 1080p; 1440p, 4K and most 60 fps
streams are VP9 or AV1. So we must not filter by codec: we sort by resolution
and frame rate first and only use the codec as a tie-breaker (VP9 before AV1,
since every decoder handles VP9). AV1 files still work: frame extraction
falls back to ffmpeg when OpenCV cannot decode them.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# imageio-ffmpeg ships an ffmpeg build (with VP9/AV1 decoders) used when
# OpenCV cannot decode a downloaded file.
REQUIRED_PACKAGES = ["yt-dlp[default]", "deno", "imageio-ffmpeg"]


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
    vcodec: str | None = None


def _deno_path() -> str | None:
    try:
        import deno  # type: ignore

        return deno.find_deno_bin()
    except Exception:
        return shutil.which("deno")


def find_ffmpeg() -> str | None:
    from weightmaker.video.extract import find_ffmpeg as _find

    return _find()


def format_selector(max_height: int) -> str:
    # Any codec/container: the height cap is the only filter. Which stream wins
    # is decided by format_sort below.
    h = f"[height<={max_height}]" if max_height else ""
    return f"bv*{h}/b{h}/bv*/b"


def format_sort(max_height: int) -> list[str]:
    """yt-dlp sort order: biggest resolution (up to the cap), then highest fps,
    then SDR over HDR (HDR looks washed out once decoded to 8-bit frames), then
    VP9 > H.264 > AV1 as a tie-breaker, then bitrate."""
    res = f"res:{max_height}" if max_height else "res"
    return [res, "fps", "hdr:SDR", "vcodec:vp9", "vbr", "size"]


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
        "format_sort": format_sort(max_height),
        # ASCII-only name: OpenCV on Windows cannot open non-ASCII paths.
        "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
        "windowsfilenames": True,
        "noplaylist": True,
        "progress_hooks": [hook],
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        opts["ffmpeg_location"] = ffmpeg
    deno_bin = _deno_path()
    if deno_bin:
        opts["js_runtimes"] = {"deno": {"path": deno_bin}}
        # Make sure child processes can find it too.
        os.environ["PATH"] = str(Path(deno_bin).parent) + os.pathsep + os.environ.get("PATH", "")

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info.get("_type") == "playlist":
            info = next((e for e in info.get("entries") or [] if e), None)
            if info is None:
                raise RuntimeError("The link is a playlist with no downloadable videos "
                                   "(they may be private, deleted or region-locked).")
        req = (info.get("requested_downloads") or [{}])[0]
        path = Path(req.get("filepath") or ydl.prepare_filename(info))

    return DownloadResult(
        path=path,
        title=info.get("title") or path.stem,
        width=info.get("width"),
        height=info.get("height"),
        fps=info.get("fps"),
        duration=info.get("duration"),
        vcodec=info.get("vcodec"),
    )
