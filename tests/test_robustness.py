"""Robustness checks: UTF-8 file I/O and augmentation of imperfect datasets."""
import ast
from pathlib import Path

import numpy as np
import pytest
import yaml

from weightmaker.augment import pipeline
from weightmaker.augment.labels import load_dataset, read_labels
from weightmaker.augment.pipeline import AugmentConfig, augment_dataset, aug_root, remove_augmented

from conftest import make_dataset

ROOT = Path(__file__).resolve().parents[1]


def _text_io_without_encoding(path: Path) -> list[str]:
    bad = []
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        kws = {k.arg for k in node.keywords}
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr in ("read_text", "write_text"):
            if "encoding" not in kws:
                bad.append(f"{path.relative_to(ROOT)}:{node.lineno} {f.attr}()")
        elif isinstance(f, ast.Name) and f.id == "open":
            mode = node.args[1] if len(node.args) > 1 else next(
                (k.value for k in node.keywords if k.arg == "mode"), None)
            binary = isinstance(mode, ast.Constant) and "b" in str(mode.value)
            if not binary and "encoding" not in kws:
                bad.append(f"{path.relative_to(ROOT)}:{node.lineno} open()")
    return bad


def test_text_files_are_read_and_written_as_utf8():
    # Windows defaults to the ANSI code page (cp1252 etc.), while Ultralytics
    # reads data.yaml as UTF-8. Every text read/write must name its encoding,
    # or non-ASCII class names and folder paths get garbled.
    bad = []
    for py in sorted([*(ROOT / "weightmaker").rglob("*.py"), *(ROOT / "tools").rglob("*.py")]):
        bad += _text_io_without_encoding(py)
    assert not bad, "Text I/O without encoding=:\n" + "\n".join(bad)


def test_read_labels_skips_broken_lines(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("0 0.5 0.5 0.2 0.2\nfoo 0.1 0.1 0.1 0.1\n1 0.5\n0 nan 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.1\n",
                 encoding="utf-8")
    inst = read_labels(p, 100, 100, "detect")
    assert [i.cls for i in inst] == [0, 1]
    # odd number of polygon values, and pose lines missing keypoints
    p.write_text("0 0.1 0.1 0.5 0.1 0.5\n0 0.1 0.1 0.5 0.1 0.5 0.5\n", encoding="utf-8")
    assert len(read_labels(p, 100, 100, "segment")) == 1
    p.write_text("0 0.5 0.5 0.2 0.2 0.4 0.5\n0 0.5 0.5 0.2 0.2 0.4 0.5 2 0.5 0.5 2 0.6 0.5 2\n", encoding="utf-8")
    assert len(read_labels(p, 100, 100, "pose", [3, 3])) == 1


def test_augment_keeps_non_ascii_names_and_paths(tmp_path):
    root = make_dataset(tmp_path / "Projekt Straße é", n_train=3, n_val=1)
    cfg = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    cfg["names"] = {0: "Fußgänger", 1: "雪"}
    (root / "data.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    assert augment_dataset(root, AugmentConfig(copies_per_image=1, seed=1)) == 3
    out = yaml.safe_load((aug_root(load_dataset(root)) / "data.yaml").read_bytes().decode("utf-8"))
    assert out["names"] == {0: "Fußgänger", 1: "雪"}
    assert all(Path(p).exists() for p in out["train"][:1])


def test_augment_skips_bad_images_instead_of_failing(tmp_path):
    root = make_dataset(tmp_path / "ds", n_train=4, n_val=1)
    (root / "labels" / "train" / "train000.txt").write_text("garbage line\n0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (root / "images" / "train" / "train001.jpg").write_bytes(b"not a jpeg")
    written = augment_dataset(root, AugmentConfig(copies_per_image=1, seed=1))
    assert written == 3  # the unreadable image is skipped, the broken label line is dropped


def test_failed_run_leftovers_are_cleaned_next_time(tmp_path, monkeypatch):
    root = make_dataset(tmp_path / "ds", n_train=3, n_val=1)

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(pipeline, "_write_aug_yaml", boom)
    with pytest.raises(OSError):
        augment_dataset(root, AugmentConfig(copies_per_image=2, seed=1))
    leftovers = aug_root(load_dataset(root))
    assert any((leftovers / "images" / "train").iterdir())
    assert remove_augmented(root) == 6
    assert not leftovers.exists()
