import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_dataset(root: Path, task: str = "detect", n_train: int = 6, n_val: int = 2, size=(320, 240)) -> Path:
    """Synthetic dataset: coloured rectangles on noise, labelled per task."""
    rng = np.random.default_rng(0)
    w, h = size
    for split, n in (("train", n_train), ("val", n_val)):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img = rng.integers(0, 80, (h, w, 3), dtype=np.uint8)
            lines = []
            for _ in range(2):
                bw, bh = rng.integers(30, 80, 2)
                x1, y1 = rng.integers(10, w - bw - 10), rng.integers(10, h - bh - 10)
                cls = int(rng.integers(0, 2))
                cv2.rectangle(img, (int(x1), int(y1)), (int(x1 + bw), int(y1 + bh)),
                              (0, 200, 0) if cls == 0 else (0, 0, 220), -1)
                cx, cy = (x1 + bw / 2) / w, (y1 + bh / 2) / h
                if task == "segment":
                    pts = [x1, y1, x1 + bw, y1, x1 + bw, y1 + bh, x1, y1 + bh]
                    lines.append(" ".join([str(cls)] + [f"{p / (w if j % 2 == 0 else h):.6f}" for j, p in enumerate(pts)]))
                else:
                    s = f"{cls} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}"
                    if task == "pose":  # 3 keypoints: left, centre, right
                        for kx, ky in ((x1 + 5, y1 + bh / 2), (x1 + bw / 2, y1 + bh / 2), (x1 + bw - 5, y1 + bh / 2)):
                            s += f" {kx / w:.6f} {ky / h:.6f} 2"
                    lines.append(s)
            cv2.imwrite(str(root / "images" / split / f"{split}{i:03d}.jpg"), img)
            (root / "labels" / split / f"{split}{i:03d}.txt").write_text("\n".join(lines) + "\n")
    cfg = {"path": str(root), "train": "images/train", "val": "images/val", "names": {0: "green", 1: "red"}}
    if task == "pose":
        cfg["kpt_shape"] = [3, 3]
        cfg["flip_idx"] = [2, 1, 0]
    (root / "data.yaml").write_text(yaml.safe_dump(cfg))
    return root


@pytest.fixture
def dataset_factory(tmp_path):
    def f(task="detect", **kw):
        return make_dataset(tmp_path / task, task, **kw)
    return f
