"""Extract frames from a video into a project's image folder.

Besides sampling every N seconds, two filters keep the dataset useful:

* near-duplicate skipping: a frame that looks almost the same as the last
  kept frame is dropped (static scenes otherwise flood the dataset);
* blur skipping: frames whose Laplacian variance is below a threshold
  (motion blur, scene fades) are dropped.

Frames are decoded with OpenCV when it can read the file. YouTube 4K/60 fps
downloads are VP9 or AV1 (in .webm/.mp4); if this OpenCV build cannot decode
the codec we stream frames from ffmpeg instead (system ffmpeg, or the one from
the ``imageio-ffmpeg`` package), using NVDEC on NVIDIA GPUs when available.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np


@dataclass
class ExtractSettings:
    every_seconds: float = 0.5
    start_seconds: float = 0.0
    end_seconds: float = 0.0  # 0 = until the end
    max_frames: int = 0  # 0 = unlimited
    dedupe_threshold: float = 4.0  # mean abs pixel difference (0-255) on a small thumbnail; 0 = off
    blur_threshold: float = 0.0  # Laplacian variance; 0 = off
    max_side: int = 0  # downscale so the longest side is at most this; 0 = keep
    image_format: str = "jpg"  # jpg | png
    jpeg_quality: int = 95


@dataclass
class ExtractStats:
    saved: int = 0
    skipped_duplicate: int = 0
    skipped_blurry: int = 0
    skipped_existing: int = 0  # already in the folder (kept as-is so their labels stay valid)
    frames_read: int = 0


def imwrite_unicode(path: Path, img: np.ndarray, params: list[int] | None = None) -> bool:
    """cv2.imwrite that works with non-ASCII Windows paths."""
    ok, buf = cv2.imencode(path.suffix, img, params or [])
    if ok:
        path.write_bytes(buf.tobytes())
    return ok


def imread_unicode(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def _thumb(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA).astype(np.int16)


def sharpness(img: np.ndarray) -> float:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, std = cv2.meanStdDev(cv2.Laplacian(g, cv2.CV_32F))
    return float(std[0, 0]) ** 2


def _prefix(video: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", video.stem)[:40].strip("_") or "frame"


def _sane_fps(fps: float) -> float:
    """OpenCV reports 0, NaN or absurd rates (e.g. 1000) for some WebM/VFR files."""
    try:
        fps = float(fps)
    except (TypeError, ValueError):
        return 30.0
    return fps if 0.5 <= fps <= 480 else 30.0


def _sane_count(n: float) -> int:
    """OpenCV reports a negative or huge frame count for some WebM files; 0 means unknown."""
    try:
        n = int(n)
    except (TypeError, ValueError, OverflowError):
        return 0
    return n if 0 < n < 10**9 else 0


FFMPEG_PACKAGE = "imageio-ffmpeg"
_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW


def find_ffmpeg() -> str | None:
    """Path to an ffmpeg executable: imageio-ffmpeg's bundled build first
    (known to include VP9 and AV1 decoders), then one on PATH."""
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:  # noqa: BLE001
        pass
    return shutil.which("ffmpeg")


def opencv_can_decode(video: Path) -> bool:
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            return False
        ok, frame = cap.read()
        return bool(ok) and frame is not None and frame.size > 0
    finally:
        cap.release()


def needs_ffmpeg(video: Path) -> bool:
    """True when OpenCV can't decode ``video`` and no ffmpeg is available yet."""
    return not opencv_can_decode(video) and find_ffmpeg() is None


def _ffmpeg_probe(ffmpeg: str, video: Path) -> dict:
    """fps/size/duration from ffmpeg's stderr banner (no ffprobe needed)."""
    out = subprocess.run([ffmpeg, "-hide_banner", "-i", str(video)], capture_output=True, text=True,
                         errors="replace", creationflags=_NO_WINDOW).stderr
    info = {"fps": 30.0, "width": 0, "height": 0, "duration": 0.0, "codec": ""}
    m = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", out)
    if m:
        info["duration"] = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
    lines = out.splitlines()
    for i, line in enumerate(lines):
        if "Video:" not in line:
            continue
        m = re.search(r"Video: (\w+)", line)
        info["codec"] = m[1] if m else ""
        m = re.search(r"\b(\d{2,5})x(\d{2,5})\b", line)
        if m:
            info["width"], info["height"] = int(m[1]), int(m[2])
        m = re.search(r"([\d.]+) fps", line) or re.search(r"([\d.]+) tbr", line)
        if m:
            info["fps"] = float(m[1]) or 30.0
        # Phone videos are often stored landscape with a rotation tag. ffmpeg
        # auto-rotates while decoding, so the frames it pipes out are HxW, not
        # the coded WxH printed above. Reading them with the coded size would
        # silently scramble every frame (the byte count is the same).
        if _stream_rotation(lines[i + 1:]) % 180 == 90:
            info["width"], info["height"] = info["height"], info["width"]
        break
    info["frames"] = int(round(info["duration"] * info["fps"]))
    return info


def _stream_rotation(lines: list[str]) -> int:
    """Rotation in degrees from the lines that follow a stream's ``Video:`` line
    in ffmpeg's banner: ``displaymatrix: rotation of -90.00 degrees`` (ffmpeg 5+)
    or ``rotate : 90`` (older builds). 0 when the stream has no rotation tag."""
    for line in lines:
        if re.match(r"\s*(Stream #|Input #|Output #|At least one)", line):
            break
        m = re.search(r"rotation of (-?[\d.]+) degrees", line) or re.search(r"^\s*rotate\s*:\s*(-?[\d.]+)", line)
        if m:
            return int(round(float(m[1]))) % 360
    return 0


def video_info(video: Path) -> dict:
    if not opencv_can_decode(video):
        ffmpeg = find_ffmpeg()
        if ffmpeg:
            info = _ffmpeg_probe(ffmpeg, video)
            info.pop("codec", None)
            return info
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video}")
    info = {
        "fps": _sane_fps(cap.get(cv2.CAP_PROP_FPS)),
        "frames": _sane_count(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    info["duration"] = info["frames"] / info["fps"] if info["fps"] else 0
    return info


def _opencv_frames(video: Path, start: int, end: int, step: int,
                   is_cancelled: Callable[[], bool] | None) -> Iterator[tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video}. If the path has non-English characters, rename or move it.")
    try:
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        idx = start
        while idx < end:
            if is_cancelled and is_cancelled():
                return
            if (idx - start) % step:
                if not cap.grab():
                    return
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                return
            yield idx, frame
            idx += 1
    finally:
        cap.release()


def _ffmpeg_frames(ffmpeg: str, video: Path, fps: float, width: int, height: int, start: int, end: int,
                   step: int, is_cancelled: Callable[[], bool] | None) -> Iterator[tuple[int, np.ndarray]]:
    """Decode with ffmpeg and pipe only every ``step``-th frame as raw BGR."""
    if not (width and height):
        raise IOError(f"ffmpeg could not read the video size of {video}")
    vf = f"select=not(mod(n\\,{step}))"
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-hwaccel", "auto"]
    if start:
        cmd += ["-ss", f"{start / fps:.6f}"]
    cmd += ["-i", str(video), "-map", "0:v:0", "-an", "-sn", "-vf", vf, "-fps_mode", "passthrough",
            "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
    # Drain stderr on a side thread. Windows pipe buffers are only a few KB, so
    # a damaged stream that makes ffmpeg log many decode errors would otherwise
    # block ffmpeg on stderr while we block on stdout: a silent hang.
    err_tail: deque[bytes] = deque(maxlen=64)

    def drain() -> None:
        for line in iter(proc.stderr.readline, b""):
            err_tail.append(line)

    drainer = threading.Thread(target=drain, name="ffmpeg-stderr", daemon=True)
    drainer.start()
    size = width * height * 3
    idx = start
    try:
        while idx < end:
            if is_cancelled and is_cancelled():
                return
            frame = np.empty((height, width, 3), np.uint8)
            if proc.stdout.readinto(memoryview(frame).cast("B")) < size:
                break
            yield idx, frame
            idx += step
    finally:
        proc.stdout.close()
        try:
            proc.kill()
        except OSError:
            pass
        proc.wait()
        drainer.join(timeout=5)
        proc.stderr.close()
        err = b"".join(err_tail).decode(errors="replace").strip()
    if idx == start and err:
        raise IOError(f"ffmpeg could not decode {video.name}: {err[-500:]}")


def extract_frames(
    video: Path,
    out_dir: Path,
    settings: ExtractSettings,
    progress: Callable[[float, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> ExtractStats:
    out_dir.mkdir(parents=True, exist_ok=True)
    use_opencv = opencv_can_decode(video)
    if use_opencv:
        cap = cv2.VideoCapture(str(video))
        fps = _sane_fps(cap.get(cv2.CAP_PROP_FPS))
        total = _sane_count(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
    else:
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise IOError(f"OpenCV cannot decode {video.name} (probably VP9/AV1, which YouTube uses for 1440p, "
                          f"4K and 60 fps). Install ffmpeg ({FFMPEG_PACKAGE}) and try again. If the path has "
                          "non-English characters, rename or move it.")
        meta = _ffmpeg_probe(ffmpeg, video)
        fps, total = meta["fps"], meta["frames"]

    start = max(0, int(settings.start_seconds * fps))
    end = int(settings.end_seconds * fps) if settings.end_seconds > 0 else (total or 10**12)
    if not use_opencv and settings.end_seconds <= 0:
        end = 10**12  # duration-based count is approximate; read until ffmpeg stops
    step = max(1, round(settings.every_seconds * fps))
    if use_opencv:
        frames = _opencv_frames(video, start, end, step, is_cancelled)
    else:
        frames = _ffmpeg_frames(ffmpeg, video, fps, meta["width"], meta["height"], start, end, step, is_cancelled)

    ext = ".png" if settings.image_format.lower() == "png" else ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, int(settings.jpeg_quality)] if ext == ".jpg" else [cv2.IMWRITE_PNG_COMPRESSION, 3]
    prefix = _prefix(video)
    stats = ExtractStats()
    last_thumb = None
    span = max(1, min(end, total or end) - start)

    def save(frame: np.ndarray, path: Path) -> None:
        if settings.max_side and max(frame.shape[:2]) > settings.max_side:
            s = settings.max_side / max(frame.shape[:2])
            frame = cv2.resize(frame, (round(frame.shape[1] * s), round(frame.shape[0] * s)),
                               interpolation=cv2.INTER_AREA)
        if not imwrite_unicode(path, frame, params):
            raise IOError(f"Could not write {path}")

    # Decoding stays on this thread (frames arrive in order, and the duplicate
    # check needs the previous kept frame). Resizing, JPEG/PNG encoding and the
    # disk write run on a few worker threads; OpenCV releases the GIL there.
    # The queue is bounded so 4K frames can't pile up in memory.
    workers = max(1, min(8, (os.cpu_count() or 4) // 2))
    pending: deque[Future] = deque()
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="frame-writer")
    try:
        for cur, frame in frames:
            stats.frames_read += 1

            if settings.blur_threshold > 0 and sharpness(frame) < settings.blur_threshold:
                stats.skipped_blurry += 1
                continue
            if settings.dedupe_threshold > 0:
                t = _thumb(frame)
                if last_thumb is not None and float(cv2.norm(t, last_thumb, cv2.NORM_L1)) / t.size \
                        < settings.dedupe_threshold:
                    stats.skipped_duplicate += 1
                    continue
                last_thumb = t

            path = out_dir / f"{prefix}_{cur:07d}{ext}"
            if path.exists():
                # Re-extracting into an existing project: never overwrite a frame,
                # since it may already have labels drawn on it.
                stats.skipped_existing += 1
                continue
            pending.append(pool.submit(save, frame, path))
            while len(pending) > workers * 2:
                pending.popleft().result()
            stats.saved += 1
            if progress:
                progress(min(1.0, (cur - start) / span),
                         f"Saved {stats.saved} frames ({stats.skipped_duplicate} duplicates, "
                         f"{stats.skipped_blurry} blurry skipped)")
            if settings.max_frames and stats.saved >= settings.max_frames:
                break
        while pending:
            pending.popleft().result()
    finally:
        frames.close()
        for f in pending:
            f.cancel()
        pool.shutdown(wait=True)
    if progress:
        progress(1.0, f"Done: {stats.saved} frames saved")
    return stats
