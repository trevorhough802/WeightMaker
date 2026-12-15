"""Annotation objects and YOLO label file reading/writing.

Annotations are kept in image pixel coordinates while editing and converted to
normalized YOLO text on save:

* detect:  ``cls xc yc w h``
* segment: ``cls x1 y1 x2 y2 ... xn yn``
* pose:    ``cls xc yc w h  x1 y1 v1 ... xk yk vk``   (v: 0 unlabeled, 1 occluded, 2 visible)

Any shape can be saved under any task: a polygon saved for detection becomes
its bounding box, a box saved for segmentation becomes a 4-point polygon.
"""

from __future__ import annotations

import copy
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Annotation:
    cls: int
    kind: str  # "box" | "poly" | "pose"
    box: list[float] = field(default_factory=list)  # x1, y1, x2, y2 (pixels)
    poly: list[tuple[float, float]] = field(default_factory=list)
    kpts: list[tuple[float, float, int]] = field(default_factory=list)

    def bbox(self) -> tuple[float, float, float, float]:
        if self.kind == "poly" and self.poly:
            xs = [p[0] for p in self.poly]
            ys = [p[1] for p in self.poly]
            return min(xs), min(ys), max(xs), max(ys)
        x1, y1, x2, y2 = self.box
        return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)

    def polygon(self) -> list[tuple[float, float]]:
        if self.kind == "poly":
            return list(self.poly)
        x1, y1, x2, y2 = self.bbox()
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]

    def copy(self) -> "Annotation":
        return copy.deepcopy(self)


def _clip(v: float) -> float:
    return min(1.0, max(0.0, v))


def to_yolo_line(a: Annotation, task: str, w: int, h: int, num_kpts: int = 0) -> str | None:
    """Format one annotation for ``task``. Returns None if it can't be expressed."""
    if task == "segment":
        pts = a.polygon()
        if len(pts) < 3:
            return None
        coords = " ".join(f"{_clip(x / w):.6f} {_clip(y / h):.6f}" for x, y in pts)
        return f"{a.cls} {coords}"

    x1, y1, x2, y2 = a.bbox()
    x1, x2 = max(0.0, x1), min(float(w), x2)
    y1, y2 = max(0.0, y1), min(float(h), y2)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    head = f"{a.cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
    if task != "pose":
        return head
    kpts = list(a.kpts)[:num_kpts] + [(0.0, 0.0, 0)] * max(0, num_kpts - len(a.kpts))
    parts = []
    for x, y, v in kpts:
        if v <= 0 or not (0 <= x <= w and 0 <= y <= h):
            parts.append("0.000000 0.000000 0")
        else:
            parts.append(f"{x / w:.6f} {y / h:.6f} {int(v)}")
    return head + " " + " ".join(parts) if parts else head


def parse_yolo_line(line: str, task: str, w: int, h: int, num_kpts: int = 0) -> Annotation | None:
    vals = line.split()
    if len(vals) < 5:
        return None
    try:
        cls_f = float(vals[0])
        nums = [float(v) for v in vals[1:]]
    except ValueError:
        return None
    # Hand-edited or exported-from-elsewhere files can hold "nan", "inf" or a
    # negative class. Such a line would draw nowhere (or under the wrong class
    # name, since class_names[-1] is the last class) and be saved back as is.
    if not (math.isfinite(cls_f) and cls_f >= 0 and all(math.isfinite(v) for v in nums)):
        return None
    cls = int(cls_f)

    if task == "pose" and len(nums) >= 4:
        xc, yc, bw, bh = nums[:4]
        rest = nums[4:]
        dim = 3 if num_kpts and len(rest) == num_kpts * 3 else (2 if num_kpts and len(rest) == num_kpts * 2 else 3)
        kpts = []
        for i in range(0, len(rest) - dim + 1, dim):
            x, y = rest[i] * w, rest[i + 1] * h
            # Some tools store a confidence (0..1) or other values as the third
            # number; YOLO only knows 0 (unlabeled), 1 (occluded), 2 (visible).
            v = min(2, max(0, int(rest[i + 2]))) if dim == 3 else (2 if (x or y) else 0)
            kpts.append((x, y, v))
        box = [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]
        return Annotation(cls, "pose", box=box, kpts=kpts)

    if len(nums) == 4:
        xc, yc, bw, bh = nums
        return Annotation(cls, "box", box=[(xc - bw / 2) * w, (yc - bh / 2) * h,
                                           (xc + bw / 2) * w, (yc + bh / 2) * h])
    if len(nums) >= 6 and len(nums) % 2 == 0:
        pts = [(nums[i] * w, nums[i + 1] * h) for i in range(0, len(nums), 2)]
        return Annotation(cls, "poly", poly=pts)
    return None


def load_labels(path: Path, task: str, w: int, h: int, num_kpts: int = 0) -> list[Annotation]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        a = parse_yolo_line(line, task, w, h, num_kpts)
        if a is not None:
            out.append(a)
    return out


def write_text_atomic(path: Path, text: str) -> None:
    """Write ``text`` so that ``path`` always holds either the old or the new
    content, never half a file (crash, power cut or a full disk mid-write).

    On Windows, antivirus or cloud-sync tools sometimes hold a file open for a
    moment, which makes the final rename fail with PermissionError, so it is
    retried briefly before giving up."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(10):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def save_labels(path: Path, anns: list[Annotation], task: str, w: int, h: int, num_kpts: int = 0) -> None:
    lines = [ln for a in anns if (ln := to_yolo_line(a, task, w, h, num_kpts))]
    write_text_atomic(path, "\n".join(lines) + ("\n" if lines else ""))
