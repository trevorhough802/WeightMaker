"""Model-assisted labeling with Ultralytics models.

* Auto-label: run a detector / segmenter / pose model on frames and turn its
  predictions into editable annotations. The open-vocabulary YOLOE models take
  the project's own class names as text prompts, so they can pre-label classes
  that COCO models don't know.
* Click-to-segment: SAM 2.1 turns a few clicks (or a dragged box) into a
  polygon.

Everything here needs ``ultralytics`` and PyTorch. Model weights are stored in
``%LOCALAPPDATA%/WeightMaker/models`` and are only downloaded after the user
says yes (see ``ensure_model``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from weightmaker.annotate.labels import Annotation

SAM_MODEL = "sam2.1_b.pt"
# Text encoder package for open-vocabulary YOLOE. A zip URL works without git (most Windows PCs lack it).
CLIP_SPEC = "clip @ https://github.com/ultralytics/CLIP/archive/refs/heads/main.zip"

# (label shown in the GUI, weights file, uses project class names as text prompts)
AUTO_LABEL_MODELS = [
    ("YOLOE-26 open-vocabulary, uses your class names (seg)", "yoloe-26l-seg.pt", True),
    ("YOLOE-26 open-vocabulary, small/fast (seg)", "yoloe-26s-seg.pt", True),
    ("YOLO26 COCO detector (80 classes)", "yolo26l.pt", False),
    ("YOLO26 COCO segmentation", "yolo26l-seg.pt", False),
    ("YOLO26 COCO pose (people, 17 keypoints)", "yolo26l-pose.pt", False),
    ("YOLO11 COCO detector", "yolo11l.pt", False),
]


def models_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    d = Path(base) / "WeightMaker" / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ensure_model(name_or_path: str, parent=None) -> Path | None:
    """Return a local path to the weights, asking before any download."""
    p = Path(name_or_path)
    if p.is_file():
        return p
    local = models_dir() / p.name
    if local.is_file():
        return local
    from PySide6.QtWidgets import QMessageBox

    msg = (f"The model '{p.name}' is not on this computer yet.\n\n"
           f"Download it from the Ultralytics GitHub releases into\n{local.parent}?")
    if "yoloe" in p.name:
        msg += "\n\nOpen-vocabulary models also download a small text encoder the first time."
    if QMessageBox.question(parent, "Download model", msg, QMessageBox.Yes | QMessageBox.No,
                            QMessageBox.Yes) != QMessageBox.Yes:
        return None
    from ultralytics.utils.downloads import attempt_download_asset

    try:
        attempt_download_asset(local)
        error = "" if local.is_file() else "The download finished without creating the file."
    except Exception as exc:  # noqa: BLE001  (no internet, GitHub rate limit, proxy, full disk...)
        error = str(exc) or type(exc).__name__
    if error:
        # Don't leave a half-downloaded file behind: it would be found and
        # loaded next time, failing with a confusing "corrupt weights" error.
        try:
            local.unlink()
        except OSError:
            pass
        QMessageBox.warning(parent, "Download model",
                            f"Could not download '{p.name}':\n{error[-500:]}\n\n"
                            "Check the internet connection and try again.")
        return None
    return local


def device() -> str | int:
    try:
        import torch

        return 0 if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def simplify_polygon(pts: np.ndarray, rel_eps: float = 0.0015) -> list[tuple[float, float]]:
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    if len(pts) < 3:
        return []
    eps = max(0.5, rel_eps * cv2.arcLength(pts, True))
    approx = cv2.approxPolyDP(pts, eps, True).reshape(-1, 2)
    if len(approx) < 3:
        approx = pts.reshape(-1, 2)
    return [(float(x), float(y)) for x, y in approx]


@dataclass
class Prediction:
    name: str
    conf: float
    ann: Annotation


class Labeler:
    """Caches loaded models between calls."""

    def __init__(self) -> None:
        self._models: dict[str, object] = {}
        self._prompt_classes: dict[str, list[str]] = {}

    def _load(self, weights: Path):
        key = str(weights)
        if key not in self._models:
            if "yoloe" in weights.name:
                from ultralytics import YOLOE

                self._models[key] = YOLOE(key)
            elif weights.name.startswith(("sam", "mobile_sam")):
                from ultralytics import SAM

                self._models[key] = SAM(key)
            else:
                from ultralytics import YOLO

                self._models[key] = YOLO(key)
        return self._models[key]

    def predict(self, weights: Path, image: np.ndarray, conf: float = 0.3, prompt_classes: list[str] | None = None,
                imgsz: int = 1024) -> list[Prediction]:
        model = self._load(weights)
        if prompt_classes:
            if self._prompt_classes.get(str(weights)) != prompt_classes:
                model.set_classes(prompt_classes)
                self._prompt_classes[str(weights)] = list(prompt_classes)
        r = model.predict(image, conf=conf, imgsz=imgsz, device=device(), verbose=False, retina_masks=True)[0]
        names = r.names
        out: list[Prediction] = []
        if r.boxes is None:
            return out
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        polys = r.masks.xy if r.masks is not None else None
        kpts = r.keypoints.data.cpu().numpy() if r.keypoints is not None else None
        for i in range(len(xyxy)):
            box = [float(v) for v in xyxy[i]]
            if kpts is not None:
                kp = [(float(x), float(y), 2 if c > 0.5 else 0) for x, y, c in
                      (k if len(k) == 3 else (*k, 1.0) for k in kpts[i])]
                ann = Annotation(0, "pose", box=box, kpts=kp)
            elif polys is not None and len(polys[i]) >= 3:
                ann = Annotation(0, "poly", poly=simplify_polygon(polys[i]))
            else:
                ann = Annotation(0, "box", box=box)
            out.append(Prediction(str(names[int(cls[i])]), float(confs[i]), ann))
        return out

    def segment_prompt(self, image: np.ndarray, points: list[tuple[float, float]] | None = None,
                       labels: list[int] | None = None, box: list[float] | None = None,
                       weights: Path | None = None) -> list[tuple[float, float]]:
        """Segment one object from positive/negative clicks and/or a box. Returns a polygon."""
        model = self._load(weights or (models_dir() / SAM_MODEL))
        kwargs: dict = {}
        if points:
            kwargs["points"] = [[list(p) for p in points]]
            kwargs["labels"] = [list(labels or [1] * len(points))]
        if box:
            kwargs["bboxes"] = [box]
        r = model.predict(image, device=device(), verbose=False, **kwargs)[0]
        if r.masks is None or not len(r.masks.xy):
            return []
        # Keep the largest piece when SAM returns several.
        best = max(r.masks.xy, key=lambda c: cv2.contourArea(np.asarray(c, np.float32)) if len(c) >= 3 else 0)
        return simplify_polygon(best)
