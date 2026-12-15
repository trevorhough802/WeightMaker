"""Run augmentations over a dataset's train split.

Augmented copies are written to a sibling folder ``<dataset>_aug`` with its
own data.yaml (original train + copies, original val), so rebuilding the
dataset never mixes old copies in, and they can be removed in one go. The validation split is never touched, so the
validation score still measures the model on real, unaltered frames.
"""
from __future__ import annotations

import json
import logging
import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import yaml

from ..annotate.dataset import remove_tree
from .labels import DatasetInfo, Instance, label_path_for, load_dataset, read_labels, write_labels
from .ops import OPS, ORDER, OpContext

log = logging.getLogger(__name__)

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


def _workers() -> int:
    # Leave a couple of cores for the window and the OS.
    return max(1, min(24, (os.cpu_count() or 4) - 2))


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


def aug_root(info: DatasetInfo) -> Path:
    """Sibling folder for augmented copies, e.g. <project>/dataset_aug.

    Kept outside the dataset folder because the Dataset tab deletes and
    rebuilds that folder on every split.
    """
    d = info.yaml_path.parent
    return d.parent / f"{d.name}_aug"


def aug_yaml(info: DatasetInfo) -> Path:
    return aug_root(info) / "data.yaml"


def _read_manifest(root: Path) -> dict | None:
    """The augmented folder's source.json, or None if it is missing or damaged
    (for example cut short by a crash or power loss while it was written)."""
    try:
        m = json.loads((root / "source.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return m if isinstance(m, dict) else None


def base_dataset(path: str | Path) -> DatasetInfo:
    """Load a dataset; if given an augmented data.yaml, return its source dataset.

    The augmented folder remembers its source by absolute path. If that path is
    gone (the project folder was moved or renamed) or the record is damaged, the
    sibling dataset folder (``dataset`` for ``dataset_aug``) is used instead.
    """
    info = load_dataset(path)
    root = info.yaml_path.parent
    if not (root / "source.json").exists():
        return info
    m = _read_manifest(root)
    saved = Path(str(m.get("data_yaml", ""))) if m else None
    if saved and saved.is_file():
        return load_dataset(saved)
    if root.name.endswith("_aug"):
        sibling = root.parent / root.name[: -len("_aug")] / "data.yaml"
        if sibling.is_file():
            return load_dataset(sibling)
    raise ValueError(
        f"{info.yaml_path} holds augmented copies, but the dataset they were made from "
        f"({saved or 'unknown'}) can't be found. Pick the original dataset's data.yaml instead.")


def stale_reason(info: DatasetInfo) -> str:
    """Why the augmented copies no longer match the dataset, or '' if they do."""
    root = aug_root(info)
    if not (root / "source.json").exists():
        return ""
    m = _read_manifest(root)
    if m is None:
        return "The record of how the augmented copies were made is damaged. Create the copies again."
    train = {str(p.resolve()) for p in info.train_images}
    val_names = {p.name for p in info.val_images}
    used = set(m.get("sources", []))
    if {Path(u).name for u in used} & val_names:
        return ("The dataset was re-split after the augmented copies were made, and some of them "
                "come from images that are now in validation. Create the copies again.")
    if used - train:
        return "The dataset was rebuilt after the augmented copies were made. Create the copies again."
    return ""


def _write_aug_yaml(info: DatasetInfo, root: Path) -> Path:
    src = yaml.safe_load(info.yaml_path.read_text(encoding="utf-8")) or {}
    base = info.root

    def absolute(entry):
        items = entry if isinstance(entry, list) else [entry]
        return [str(Path(e) if Path(e).is_absolute() else (base / e).resolve()) for e in items]

    cfg = dict(src)
    cfg["path"] = str(root.resolve())
    cfg["train"] = absolute(src["train"]) + ["images/train"]
    cfg["val"] = absolute(src["val"])
    if src.get("test"):
        cfg["test"] = absolute(src["test"])
    cfg["task"] = info.task
    out = root / "data.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def _write_manifest(info: DatasetInfo, root: Path, used: list[str]) -> None:
    # Write then rename, so a crash mid-write never leaves a half-written record.
    tmp = root / "source.json.tmp"
    tmp.write_text(json.dumps(
        {"data_yaml": str(info.yaml_path.resolve()), "sources": used}, indent=2), encoding="utf-8")
    os.replace(tmp, root / "source.json")


def augment_dataset(dataset: str | Path | DatasetInfo, cfg: AugmentConfig,
                    progress: Callable[[int, int, str], bool | None] | None = None) -> int:
    """Write augmented copies of every train image into <dataset>_aug/.

    That folder gets its own data.yaml whose train list is the original train
    images plus the copies, and whose val is the original val. Returns the
    number of copies written. ``progress(done, total, msg)`` may return False
    to cancel.
    """
    info = dataset if isinstance(dataset, DatasetInfo) else base_dataset(dataset)
    originals = [p for p in info.train_images if not is_augmented(p)]
    if not originals:
        raise ValueError("The train split has no images. Split the dataset first.")
    remove_augmented(info)
    root = aug_root(info)
    img_dir, lbl_dir = root / "images" / "train", root / "labels" / "train"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    # Mark the folder as ours straight away: if this run fails part-way,
    # remove_augmented() can still clear its leftovers next time instead of
    # them silently ending up in the train split.
    _write_manifest(info, root, [])
    ctx = OpContext(flip_idx=info.flip_idx, task=info.task)
    # One independent random stream per source image, so the result for a
    # fixed seed does not depend on which thread finishes first.
    seeds = np.random.SeedSequence(cfg.seed or None).spawn(len(originals))

    def work(n: int) -> int:
        try:
            return _augment_image(n)
        except Exception:  # noqa: BLE001 - one bad image must not stop the whole run
            log.exception("Skipped %s while augmenting", originals[n])
            return -1

    def _augment_image(n: int) -> int:
        src = originals[n]
        img = _imread(src)
        if img is None:
            return -1
        rng = np.random.default_rng(seeds[n])
        h, w = img.shape[:2]
        inst = read_labels(label_path_for(src), w, h, info.task, info.kpt_shape)
        for i in range(cfg.copies_per_image):
            out_img, out_inst, _ = augment_one(img.copy(), inst, cfg, rng, ctx)
            name = f"{AUG_PREFIX}{src.stem}_{i}"
            oh, ow = out_img.shape[:2]
            _imwrite(img_dir / f"{name}.jpg", out_img)
            write_labels(lbl_dir / f"{name}.txt", out_inst, ow, oh, info.task, info.kpt_shape)
        return cfg.copies_per_image

    # OpenCV and NumPy release the GIL while they work, so threads scale well
    # across cores here (decode, augment and JPEG encode run in parallel).
    written, done = 0, 0
    total = len(originals)
    ok: dict[int, bool] = {}
    with ThreadPoolExecutor(max_workers=_workers()) as pool:
        pending: dict = {}
        nxt = 0
        cancelled = False
        while pending or (nxt < total and not cancelled):
            while not cancelled and nxt < total and len(pending) < _workers() * 2:
                pending[pool.submit(work, nxt)] = nxt
                nxt += 1
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                n = pending.pop(fut)
                k = fut.result()
                ok[n] = k >= 0
                written += max(k, 0)
                done += 1
                if progress and progress(done, total, originals[n].name) is False:
                    cancelled = True
    used = [str(originals[n].resolve()) for n in sorted(ok) if ok[n]]
    _write_aug_yaml(info, root)
    _write_manifest(info, root, used)
    (root / "augment_settings.json").write_text(cfg.to_json(), encoding="utf-8")
    return written


def remove_augmented(dataset: str | Path | DatasetInfo) -> int:
    """Delete the <dataset>_aug folder. Returns how many images it held."""
    info = dataset if isinstance(dataset, DatasetInfo) else base_dataset(dataset)
    root = aug_root(info)
    if not (root / "source.json").exists():
        return 0  # never delete a folder we didn't create
    n = len(list((root / "images" / "train").glob(AUG_PREFIX + "*")))
    remove_tree(root)
    return n


def load_settings(info: DatasetInfo) -> AugmentConfig | None:
    for p in (aug_root(info) / "augment_settings.json", info.root / "augment_settings.json"):
        if p.exists():
            try:
                return AugmentConfig.from_json(p.read_text(encoding="utf-8"))
            except (ValueError, TypeError):
                pass
    return None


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
