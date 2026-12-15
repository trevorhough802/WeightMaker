"""Read and write Ultralytics YOLO label files for detect, segment and pose.

Formats (all coordinates normalised to 0..1):
  detect : cls cx cy w h
  segment: cls x1 y1 x2 y2 ...            (polygon)
  pose   : cls cx cy w h kx ky [kv] ...   (kpt_shape [K, 2] or [K, 3])

In memory everything is kept in pixels so geometric transforms are simple.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml


@dataclass
class Instance:
    cls: int
    box: np.ndarray                      # (4,) x1 y1 x2 y2 in pixels
    polygon: np.ndarray | None = None    # (N, 2) pixels
    keypoints: np.ndarray | None = None  # (K, 3) x y visibility, pixels


@dataclass
class DatasetInfo:
    root: Path
    yaml_path: Path
    names: list[str]
    task: str                            # detect | segment | pose
    kpt_shape: list[int] | None = None
    flip_idx: list[int] | None = None
    train_images: list[Path] = field(default_factory=list)
    val_images: list[Path] = field(default_factory=list)


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def label_path_for(image: Path) -> Path:
    """Ultralytics rule: swap the last 'images' path part for 'labels'."""
    parts = list(image.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def _list_images(entry, base: Path) -> list[Path]:
    entries = entry if isinstance(entry, list) else [entry]
    out: list[Path] = []
    for e in entries:
        p = Path(e)
        p = p if p.is_absolute() else base / p
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXTS)
        elif p.suffix == ".txt" and p.exists():
            out += [Path(line.strip()) if Path(line.strip()).is_absolute() else base / line.strip()
                    for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return out


def find_data_yaml(path: str | Path) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    for cand in (p / "data.yaml", p / "dataset" / "data.yaml"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"No data.yaml found in {p} or {p / 'dataset'}")


def load_dataset(path: str | Path) -> DatasetInfo:
    yaml_path = find_data_yaml(path)
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    base = Path(cfg.get("path") or yaml_path.parent)
    if not base.is_absolute():
        base = (yaml_path.parent / base).resolve()
    names = cfg.get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    kpt_shape = cfg.get("kpt_shape")
    task = cfg.get("task")
    if task not in ("detect", "segment", "pose"):
        # project.json from the annotation tool is one level above dataset/
        task = None
        for pj in (yaml_path.parent / "project.json", yaml_path.parent.parent / "project.json"):
            if pj.exists():
                import json
                task = json.loads(pj.read_text(encoding="utf-8")).get("task")
                break
    info = DatasetInfo(
        root=base, yaml_path=yaml_path, names=list(names),
        task=task or ("pose" if kpt_shape else "detect"),
        kpt_shape=kpt_shape, flip_idx=cfg.get("flip_idx"),
    )
    if cfg.get("train"):
        info.train_images = _list_images(cfg["train"], base)
    if cfg.get("val"):
        info.val_images = _list_images(cfg["val"], base)
    if info.task == "detect" and info.train_images:
        info.task = sniff_task(info.train_images[:50])
    return info


def sniff_task(images: list[Path]) -> str:
    """Guess detect vs segment from label line lengths (no task key in yaml)."""
    for img in images:
        lp = label_path_for(img)
        if lp.exists():
            for line in lp.read_text(encoding="utf-8").splitlines():
                n = len(line.split())
                if n > 5 and (n - 1) % 2 == 0 and n >= 7:
                    return "segment"
                if n == 5:
                    return "detect"
    return "detect"


def read_labels(path: Path, w: int, h: int, task: str,
                kpt_shape: list[int] | None = None) -> list[Instance]:
    if not path.exists():
        return []
    out: list[Instance] = []
    scale = np.array([w, h], dtype=np.float64)
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        vals = line.split()
        if not vals:
            continue
        # Datasets made outside WeightMaker can contain broken lines (text that
        # isn't a number, too few values). Skip those lines rather than fail
        # the whole augmentation run; Ultralytics would reject them anyway.
        try:
            cls = int(float(vals[0]))
            nums = np.array([float(v) for v in vals[1:]], dtype=np.float64)
        except ValueError:
            continue
        if len(nums) < 4 or not np.isfinite(nums).all():
            continue
        if task == "segment" and len(nums) > 4:
            if len(nums) % 2:
                continue
            poly = nums.reshape(-1, 2) * scale
            box = np.array([*poly.min(0), *poly.max(0)])
            out.append(Instance(cls, box, polygon=poly))
            continue
        cx, cy, bw, bh = nums[:4]
        box = np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        kps = None
        if task == "pose" and kpt_shape:
            k, d = kpt_shape
            if len(nums) < 4 + k * d:
                continue
            raw = nums[4:4 + k * d].reshape(k, d)
            kps = np.zeros((k, 3))
            kps[:, :2] = raw[:, :2] * scale
            kps[:, 2] = raw[:, 2] if d == 3 else 2.0
        out.append(Instance(cls, box, keypoints=kps))
    return out


def _fmt(v: float) -> str:
    return f"{v:.6f}"


def write_labels(path: Path, instances: list[Instance], w: int, h: int, task: str,
                 kpt_shape: list[int] | None = None) -> None:
    lines = []
    for inst in instances:
        if task == "segment" and inst.polygon is not None:
            poly = inst.polygon / np.array([w, h])
            lines.append(" ".join([str(inst.cls), *(_fmt(v) for v in np.clip(poly, 0, 1).ravel())]))
            continue
        x1, y1, x2, y2 = inst.box
        vals = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
        parts = [str(inst.cls), *(_fmt(v) for v in vals)]
        if task == "pose" and kpt_shape and inst.keypoints is not None:
            d = kpt_shape[1]
            for x, y, v in inst.keypoints:
                if v <= 0:
                    x = y = 0.0
                parts += [_fmt(x / w), _fmt(y / h)]
                if d == 3:
                    parts.append(_fmt(v))
        lines.append(" ".join(parts))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
