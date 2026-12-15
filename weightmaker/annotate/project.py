"""A WeightMaker project: one user-named folder holding frames, labels and settings.

Layout::

    <project>/
        project.json          task, class names, keypoint schema
        source/               downloaded video(s)
        images/all/*.jpg      extracted frames
        labels/all/*.txt      YOLO labels, one file per frame (same stem)
        dataset/              train/val split + data.yaml (built by the Dataset tab)
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

TASKS = ("detect", "segment", "pose")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Characters Windows does not allow in folder names, plus control characters.
_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def safe_folder_name(name: str) -> str:
    """Turn a user-typed project name into a valid Windows folder name."""
    cleaned = _BAD_CHARS.sub("_", name).strip().rstrip(". ")
    if not cleaned:
        raise ValueError("Project name is empty")
    if cleaned.upper().split(".")[0] in _RESERVED:
        cleaned = f"_{cleaned}"
    return cleaned[:120]


@dataclass
class KeypointSchema:
    names: list[str] = field(default_factory=list)
    # flip_idx[i] = index of the keypoint that i becomes after a horizontal flip.
    flip_idx: list[int] = field(default_factory=list)
    # Pairs of keypoint indices drawn as lines on the canvas.
    skeleton: list[list[int]] = field(default_factory=list)

    def normalized_flip_idx(self) -> list[int]:
        n = len(self.names)
        if len(self.flip_idx) == n and sorted(self.flip_idx) == list(range(n)):
            return list(self.flip_idx)
        return guess_flip_idx(self.names)


def guess_flip_idx(names: list[str]) -> list[int]:
    """Pair up left/right keypoints by name (e.g. ``left_eye`` <-> ``right_eye``)."""
    lookup = {n.lower(): i for i, n in enumerate(names)}
    out = []
    for i, n in enumerate(names):
        low = n.lower()
        partner = i
        for a, b in (("left", "right"), ("right", "left"), ("l_", "r_"), ("r_", "l_")):
            if a in low:
                j = lookup.get(low.replace(a, b, 1))
                if j is not None:
                    partner = j
                    break
        out.append(partner)
    return out


COCO_KEYPOINTS = KeypointSchema(
    names=["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
           "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
           "left_knee", "right_knee", "left_ankle", "right_ankle"],
    flip_idx=[0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15],
    skeleton=[[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7], [6, 8],
              [7, 9], [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]],
)


@dataclass
class Project:
    root: Path
    task: str = "detect"
    classes: list[str] = field(default_factory=lambda: ["object"])
    keypoints: KeypointSchema = field(default_factory=lambda: KeypointSchema(**asdict(COCO_KEYPOINTS)))
    source_url: str = ""

    # ---- paths -------------------------------------------------------------
    @property
    def name(self) -> str:
        return self.root.name

    @property
    def images_dir(self) -> Path:
        return self.root / "images" / "all"

    @property
    def labels_dir(self) -> Path:
        return self.root / "labels" / "all"

    @property
    def source_dir(self) -> Path:
        return self.root / "source"

    @property
    def dataset_dir(self) -> Path:
        return self.root / "dataset"

    @property
    def config_path(self) -> Path:
        return self.root / "project.json"

    def label_path(self, image: Path) -> Path:
        return self.labels_dir / (image.stem + ".txt")

    def label_sizes(self) -> dict[str, int]:
        """Size in bytes of every label file, keyed by image stem.

        One directory scan; much faster than calling exists()/stat() per frame,
        especially on Windows where each of those is a separate system call.
        """
        out: dict[str, int] = {}
        try:
            with os.scandir(self.labels_dir) as it:
                for e in it:
                    if e.name.endswith(".txt") and e.is_file():
                        out[e.name[:-4]] = e.stat().st_size
        except FileNotFoundError:
            pass
        return out

    def images(self) -> list[Path]:
        if not self.images_dir.exists():
            return []
        return sorted(p for p in self.images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)

    # ---- persistence -------------------------------------------------------
    @classmethod
    def create(cls, parent_dir: Path | str, name: str, **kwargs) -> "Project":
        root = Path(parent_dir) / safe_folder_name(name)
        proj = cls.load(root) if (root / "project.json").exists() else cls(root=root, **kwargs)
        proj.ensure_dirs()
        proj.save()
        return proj

    @classmethod
    def load(cls, root: Path | str) -> "Project":
        """Load ``<root>/project.json``.

        Raises ValueError with a readable message (instead of a bare
        JSONDecodeError/TypeError) when the file is damaged or was edited by
        hand into something that isn't a project, and OSError when it can't be read.
        """
        root = Path(root)
        path = root / "project.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path} is not a text file, so it can't be opened as a project.") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is damaged (line {exc.lineno}: {exc.msg}). Restore it from a backup, "
                             "or delete it and create a project with the same name and folder to recreate it; "
                             "frames and labels are kept.") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{path} does not contain WeightMaker project settings.")
        kp = data.get("keypoints") if isinstance(data.get("keypoints"), dict) else {}
        try:
            classes = _str_list(data.get("classes")) or ["object"]
            keypoints = KeypointSchema(
                names=_str_list(kp.get("names")),
                flip_idx=[int(i) for i in kp.get("flip_idx") or []],
                skeleton=[[int(a), int(b)] for a, b in kp.get("skeleton") or []],
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path} has invalid class or keypoint settings ({exc}).") from exc
        source_url = data.get("source_url")
        proj = cls(
            root=root,
            task=data.get("task") if data.get("task") in TASKS else "detect",
            classes=classes,
            keypoints=keypoints,
            source_url=source_url if isinstance(source_url, str) else "",
        )
        proj.ensure_dirs()
        return proj

    def ensure_dirs(self) -> None:
        for d in (self.images_dir, self.labels_dir, self.source_dir):
            d.mkdir(parents=True, exist_ok=True)

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        data = {
            "version": 1,
            "task": self.task,
            "classes": self.classes,
            "keypoints": asdict(self.keypoints),
            "source_url": self.source_url,
        }
        from weightmaker.annotate.labels import write_text_atomic  # retries Windows rename races

        write_text_atomic(self.config_path, json.dumps(data, indent=2, ensure_ascii=False))


def _str_list(value) -> list[str]:
    """A list of non-empty strings from JSON (a stray string or number is rejected, not split into characters)."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise TypeError(f"expected a list, got {type(value).__name__}")
    return [str(v) for v in value if str(v).strip()]


def remove_class_from_labels(labels_dir: Path, cls: int) -> int:
    """Delete every label of class ``cls`` and shift higher class ids down by one.

    Only files that actually change are rewritten, each one atomically, so a
    crash or a locked file part-way through never leaves a half-written label.
    Returns the number of labels removed.
    """
    from weightmaker.annotate.labels import write_text_atomic

    removed = 0
    for f in labels_dir.glob("*.txt"):
        original = f.read_text(encoding="utf-8", errors="replace")
        out = []
        changed = False
        for line in original.splitlines():
            parts = line.split()
            if not parts:
                continue
            try:
                c = int(float(parts[0]))
            except ValueError:  # malformed line: leave it for the user to see, don't crash
                out.append(line)
                continue
            if c == cls:
                removed += 1
                changed = True
                continue
            if c > cls:
                parts[0] = str(c - 1)
                changed = True
            out.append(" ".join(parts))
        if changed:
            write_text_atomic(f, "\n".join(out) + ("\n" if out else ""))
    return removed
