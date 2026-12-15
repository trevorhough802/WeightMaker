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

import glob
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# imageio-ffmpeg ships an ffmpeg build (with VP9/AV1 decoders) used when
# OpenCV cannot decode a downloaded file.
REQUIRED_PACKAGES = ["yt-dlp[default]", "deno", "imageio-ffmpeg"]


class Cancelled(Exception):
    pass


class DownloadFailed(RuntimeError):
    """A download error with a plain-language explanation.

    ``update_may_help`` is False when updating yt-dlp cannot fix it (private or
    removed video, no internet, full disk, bad link), so the GUI doesn't offer
    a pointless update.
    """

    def __init__(self, message: str, update_may_help: bool = True) -> None:
        super().__init__(message)
        self.update_may_help = update_may_help


_ANSI = re.compile(r"\x1b\[[0-9;]*m")

# (lower-case substrings, explanation, update_may_help). First match wins, so
# specific messages come before generic ones.
_KNOWN_ERRORS: list[tuple[tuple[str, ...], str, bool]] = [
    (("no space left on device", "[errno 28]"),
     "The disk is full. Free some space on the drive that holds the project folder, then try again.", False),
    (("sign in to confirm you're not a bot", "sign in to confirm you\u2019re not a bot"),
     "YouTube asked for a bot check and refused the download. This usually passes after a while; "
     "updating yt-dlp often helps, and so can trying from another network.", True),
    (("sign in to confirm your age", "age-restricted", "age restricted"),
     "This video is age-restricted, so YouTube only serves it to signed-in accounts. "
     "WeightMaker downloads without signing in; use a video file you already have instead.", False),
    (("private video",),
     "This video is private. Ask the owner for a copy or use a video file you already have.", False),
    (("members-only", "join this channel"),
     "This video is for channel members only and can't be downloaded without signing in.", False),
    (("this live event will begin", "premieres in", "premiere will begin"),
     "This live stream or premiere hasn't started yet. Try again once it has finished.", False),
    (("not available in your country", "geo restriction", "geo-restricted"),
     "This video is blocked in your region.", False),
    (("video unavailable", "has been removed", "account associated with this video has been terminated"),
     "This video is unavailable (removed, made private or blocked). Check the link in a browser.", False),
    (("unsupported url", "is not a valid url"),
     "That doesn't look like a video link yt-dlp understands. Check the URL "
     "(copy it from the browser's address bar).", False),
    (("getaddrinfo failed", "failed to resolve", "name or service not known", "errno 11001",
      "network is unreachable", "no route to host", "timed out", "connection refused",
      "connection reset", "remote end closed connection"),
     "Couldn't reach YouTube. Check your internet connection (and any VPN, proxy or firewall), "
     "then try again.", False),
    (("http error 403", "requested format is not available", "unable to extract", "signature",
      "nsig", "po token", "precondition check failed"),
     "YouTube changed something on its side that this version of yt-dlp can't handle.", True),
]


def explain_download_error(text: str) -> tuple[str, bool]:
    """Turn a raw yt-dlp error into ``(message, update_may_help)``.

    The message keeps yt-dlp's own text (minus colour codes and the ``ERROR:``
    prefix) after the explanation, so nothing useful is lost.
    """
    raw = _ANSI.sub("", str(text)).strip()
    if raw.upper().startswith("ERROR:"):
        raw = raw[6:].strip()
    low = raw.lower()
    for needles, explanation, update in _KNOWN_ERRORS:
        if any(n in low for n in needles):
            return f"{explanation}\n\nyt-dlp said: {raw}", update
    return raw or "The download failed for an unknown reason.", True


def _find_download(out_dir: Path, info: dict, expected: Path) -> Path:
    """yt-dlp's reported path can differ from the real file name (a different
    extension after a remux, or Windows filename sanitising). Fall back to the
    finished file named after the video id."""
    if expected.is_file():
        return expected
    vid = info.get("id")
    if vid:
        found = [p for p in out_dir.glob(f"{glob.escape(vid)}.*")
                 if p.is_file() and p.suffix.lower() not in (".part", ".ytdl", ".json", ".tmp")]
        if found:
            return max(found, key=lambda p: p.stat().st_size)
    raise DownloadFailed(f"yt-dlp finished but the video file was not found in {out_dir}. "
                         "Antivirus software may have removed or locked it.", update_may_help=False)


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

    download_error = getattr(getattr(yt_dlp, "utils", None), "DownloadError", None)
    with yt_dlp.YoutubeDL(opts) as ydl:
        try:
            info = ydl.extract_info(url, download=True)
        except Cancelled:
            raise
        except Exception as exc:
            if download_error is None or not isinstance(exc, download_error):
                raise
            cause = getattr(exc, "exc_info", None)
            if cause and isinstance(cause[1], Cancelled):
                raise Cancelled() from None
            message, update = explain_download_error(str(exc))
            raise DownloadFailed(message, update) from exc
        if info is None:
            raise DownloadFailed("yt-dlp returned no video for this link.", update_may_help=True)
        if info.get("_type") == "playlist":
            info = next((e for e in info.get("entries") or [] if e), None)
            if info is None:
                raise DownloadFailed("The link is a playlist with no downloadable videos "
                                     "(they may be private, deleted or region-locked).", update_may_help=False)
        req = (info.get("requested_downloads") or [{}])[0]
        path = _find_download(out_dir, info, Path(req.get("filepath") or ydl.prepare_filename(info)))

    return DownloadResult(
        path=path,
        title=info.get("title") or path.stem,
        width=info.get("width"),
        height=info.get("height"),
        fps=info.get("fps"),
        duration=info.get("duration"),
        vcodec=info.get("vcodec"),
    )
