"""Run augmentations over a dataset's train split.

Augmented copies are written next to the originals with an ``aug_`` prefix,
so Ultralytics picks them up with no change to data.yaml, and they can be
removed again in one go. The validation split is never touched, so the
validation score still measures the model on real, unaltered frames.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .labels import DatasetInfo, Instance, label_path_for, load_dataset, read_labels, write_labels
from .ops import OPS, ORDER, OpContext

AUG_PREFIX = "aug_"


@dataclass
class OpSetting:
    enabled: bool = False
    prob: float = 0.5       # chance this op is used on a given copy
    strength: float = 0.5   # 0..1


def _default_ops() -> dict[str, OpSetting]:
    # GUESS: sensible starting mix for footage from varied scenes.
    on = {"rotate", "hflip", "gaussian_blur", "tint", "brightness_contrast", "fog", "night", "rain"}
    return {k: OpSetting(enabled=k in on, prob=0.5, strength=OPS[k][3]) for k in ORDER}


@dataclass
class AugmentConfig:
    copies_per_image: int = 2
    max_ops_per_copy: int = 3
    seed: int = 0
    ops: dict[str, OpSetting] = field(default_factory=_default_ops)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "AugmentConfig":
        d = json.loads(text)
        ops = _default_ops()
        for k, v in d.pop("ops", {}).items():
            if k in ops:
                ops[k] = OpSetting(**v)
        return cls(ops=ops, **d)


def _imread(path: Path):
    # cv2.imread can't open non-ASCII Windows paths; imdecode can.
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _imwrite(path: Path, img) -> None:
    ok, buf = cv2.imencode(path.suffix or ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise IOError(f"Could not encode {path}")
    buf.tofile(str(path))


def augment_one(img, instances: list[Instance], cfg: AugmentConfig, rng: np.random.Generator,
                ctx: OpContext) -> tuple[np.ndarray, list[Instance], list[str]]:
    enabled = [k for k in ORDER if cfg.ops[k].enabled]
    if not enabled:
        return img, instances, []
    chosen = [k for k in enabled if rng.random() < cfg.ops[k].prob]
    if not chosen:
        chosen = [enabled[rng.integers(len(enabled))]]  # every copy must differ
    if cfg.max_ops_per_copy and len(chosen) > cfg.max_ops_per_copy:
        keep = set(rng.choice(chosen, cfg.max_ops_per_copy, replace=False).tolist())
        chosen = [k for k in chosen if k in keep]
    for k in chosen:
        img, instances = OPS[k][2](img, instances, rng, cfg.ops[k].strength, ctx)
    return img, instances, chosen


def is_augmented(p: Path) -> bool:
    return p.name.startswith(AUG_PREFIX)


def augment_dataset(dataset: str | Path | DatasetInfo, cfg: AugmentConfig,
                    progress: Callable[[int, int, str], bool | None] | None = None) -> int:
    """Write augmented copies for every original train image. Returns count written.

    ``progress(done, total, message)`` may return False to cancel.
    """
    info = dataset if isinstance(dataset, DatasetInfo) else load_dataset(dataset)
    originals = [p for p in info.train_images if not is_augmented(p)]
    if not originals:
        raise ValueError("The train split has no images. Split the dataset first.")
    ctx = OpContext(flip_idx=info.flip_idx, task=info.task)
    rng = np.random.default_rng(cfg.seed or None)
    written = 0
    total = len(originals)
    for n, src in enumerate(originals):
        img = _imread(src)
        if img is None:
            continue
        h, w = img.shape[:2]
        inst = read_labels(label_path_for(src), w, h, info.task, info.kpt_shape)
        for i in range(cfg.copies_per_image):
            out_img, out_inst, _ = augment_one(img.copy(), inst, cfg, rng, ctx)
            dst = src.with_name(f"{AUG_PREFIX}{src.stem}_{i}.jpg")
            oh, ow = out_img.shape[:2]
            _imwrite(dst, out_img)
            write_labels(label_path_for(dst), out_inst, ow, oh, info.task, info.kpt_shape)
            written += 1
        if progress and progress(n + 1, total, src.name) is False:
            break
    # Ultralytics caches the label list; drop it so new files are picked up.
    for cache in {label_path_for(p).parent for p in originals}:
        for c in cache.parent.glob(cache.name + "*.cache"):
            c.unlink(missing_ok=True)
    (info.root / "augment_settings.json").write_text(cfg.to_json())
    return written


def remove_augmented(dataset: str | Path | DatasetInfo) -> int:
    info = dataset if isinstance(dataset, DatasetInfo) else load_dataset(dataset)
    dirs = {p.parent for p in info.train_images}
    n = 0
    for d in dirs:
        for img in d.glob(AUG_PREFIX + "*"):
            label_path_for(img).unlink(missing_ok=True)
            img.unlink(missing_ok=True)
            n += 1
    return n


def draw_instances(img, instances: list[Instance], names: list[str] | None = None):
    """Overlay labels for the preview pane."""
    out = img.copy()
    rng = np.random.default_rng(1)
    colours = [tuple(int(c) for c in rng.integers(60, 255, 3)) for _ in range(64)]
    for inst in instances:
        col = colours[inst.cls % 64]
        x1, y1, x2, y2 = inst.box.astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        if names and inst.cls < len(names):
            cv2.putText(out, names[inst.cls], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        if inst.polygon is not None:
            cv2.polylines(out, [inst.polygon.astype(np.int32)], True, col, 1)
        if inst.keypoints is not None:
            for x, y, v in inst.keypoints:
                if v > 0:
                    cv2.circle(out, (int(x), int(y)), 3, (0, 255, 255), -1)
    return out
