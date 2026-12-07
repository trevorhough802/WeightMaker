"""Extract frames from a video into a project's image folder.

Besides sampling every N seconds, two filters keep the dataset useful:

* near-duplicate skipping: a frame that looks almost the same as the last
  kept frame is dropped (static scenes otherwise flood the dataset);
* blur skipping: frames whose Laplacian variance is below a threshold
  (motion blur, scene fades) are dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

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
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def _prefix(video: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", video.stem)[:40].strip("_") or "frame"


def video_info(video: Path) -> dict:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video}")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    info["duration"] = info["frames"] / info["fps"] if info["fps"] else 0
    return info


def extract_frames(
    video: Path,
    out_dir: Path,
    settings: ExtractSettings,
    progress: Callable[[float, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> ExtractStats:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video}. If the path has non-English characters, rename or move it.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    start = max(0, int(settings.start_seconds * fps))
    end = int(settings.end_seconds * fps) if settings.end_seconds > 0 else (total or 10**12)
    step = max(1, round(settings.every_seconds * fps))
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    ext = ".png" if settings.image_format.lower() == "png" else ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, int(settings.jpeg_quality)] if ext == ".jpg" else [cv2.IMWRITE_PNG_COMPRESSION, 3]
    prefix = _prefix(video)
    stats = ExtractStats()
    last_thumb = None
    idx = start
    span = max(1, min(end, total or end) - start)

    try:
        while idx < end:
            if is_cancelled and is_cancelled():
                break
            if (idx - start) % step:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            stats.frames_read += 1
            cur = idx
            idx += 1

            if settings.blur_threshold > 0 and sharpness(frame) < settings.blur_threshold:
                stats.skipped_blurry += 1
                continue
            if settings.dedupe_threshold > 0:
                t = _thumb(frame)
                if last_thumb is not None and float(np.abs(t - last_thumb).mean()) < settings.dedupe_threshold:
                    stats.skipped_duplicate += 1
                    continue
                last_thumb = t

            if settings.max_side and max(frame.shape[:2]) > settings.max_side:
                s = settings.max_side / max(frame.shape[:2])
                frame = cv2.resize(frame, (round(frame.shape[1] * s), round(frame.shape[0] * s)),
                                   interpolation=cv2.INTER_AREA)
            imwrite_unicode(out_dir / f"{prefix}_{cur:07d}{ext}", frame, params)
            stats.saved += 1
            if progress:
                progress(min(1.0, (cur - start) / span),
                         f"Saved {stats.saved} frames ({stats.skipped_duplicate} duplicates, "
                         f"{stats.skipped_blurry} blurry skipped)")
            if settings.max_frames and stats.saved >= settings.max_frames:
                break
    finally:
        cap.release()
    if progress:
        progress(1.0, f"Done: {stats.saved} frames saved")
    return stats
