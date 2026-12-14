from pathlib import Path

import cv2
import numpy as np
import pytest

from weightmaker.annotate.dataset import BuildSettings, build_dataset
from weightmaker.annotate.labels import Annotation, load_labels, parse_yolo_line, save_labels, to_yolo_line
from weightmaker.annotate.project import (
    COCO_KEYPOINTS, Project, guess_flip_idx, remove_class_from_labels, safe_folder_name,
)
from weightmaker.video.extract import ExtractSettings, extract_frames


def test_safe_folder_name():
    assert safe_folder_name('my: cars/day?') == "my_ cars_day_"
    assert safe_folder_name("CON") == "_CON"
    with pytest.raises(ValueError):
        safe_folder_name("  ")


def test_guess_flip_idx_matches_coco():
    assert guess_flip_idx(COCO_KEYPOINTS.names) == COCO_KEYPOINTS.flip_idx


@pytest.mark.parametrize("task", ["detect", "segment"])
def test_box_roundtrip(task):
    a = Annotation(2, "box", box=[10, 20, 110, 70])
    line = to_yolo_line(a, task, 200, 100)
    b = parse_yolo_line(line, task, 200, 100)
    assert b.cls == 2
    assert np.allclose(b.bbox(), (10, 20, 110, 70), atol=0.01)


def test_polygon_to_detect_uses_bbox():
    a = Annotation(0, "poly", poly=[(10, 10), (50, 20), (30, 60)])
    assert to_yolo_line(a, "detect", 100, 100) == "0 0.300000 0.350000 0.400000 0.500000"


def test_pose_roundtrip_and_padding(tmp_path):
    a = Annotation(0, "pose", box=[0, 0, 100, 100], kpts=[(10, 10, 2), (20, 20, 1)])
    f = tmp_path / "x.txt"
    save_labels(f, [a], "pose", 200, 200, num_kpts=3)
    parts = f.read_text().split()
    assert len(parts) == 5 + 3 * 3
    assert parts[-3:] == ["0.000000", "0.000000", "0"]
    (b,) = load_labels(f, "pose", 200, 200, 3)
    assert b.kpts[0] == pytest.approx((10, 10, 2))
    assert b.kpts[1][2] == 1 and b.kpts[2][2] == 0


def test_degenerate_shapes_dropped():
    assert to_yolo_line(Annotation(0, "box", box=[5, 5, 5.2, 30]), "detect", 100, 100) is None
    assert to_yolo_line(Annotation(0, "poly", poly=[(1, 1), (2, 2)]), "segment", 100, 100) is None


def _make_video(path: Path, frames: int = 60, fps: int = 30) -> None:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    for i in range(frames):
        img = np.zeros((120, 160, 3), np.uint8)
        if i >= 30:  # second half is static -> duplicates
            img[:] = 128
        else:
            cv2.rectangle(img, (i * 4, 20), (i * 4 + 30, 60), (0, 255, 0), -1)
        w.write(img)
    w.release()


def test_extract_frames_interval_and_dedupe(tmp_path):
    vid = tmp_path / "clip.mp4"
    _make_video(vid)
    out = tmp_path / "frames"
    stats = extract_frames(vid, out, ExtractSettings(every_seconds=0.1, dedupe_threshold=2.0))
    files = sorted(out.glob("*.jpg"))
    assert stats.saved == len(files)
    assert stats.skipped_duplicate >= 5  # static half collapses to one frame
    assert files[0].name == "clip_0000000.jpg"
    assert stats.frames_read == 20 and stats.saved == 11  # 10 moving + 1 static


def test_extract_max_frames_and_resize(tmp_path):
    vid = tmp_path / "clip.mp4"
    _make_video(vid)
    stats = extract_frames(vid, tmp_path / "f", ExtractSettings(every_seconds=0.05, dedupe_threshold=0,
                                                                  max_frames=4, max_side=80, image_format="png"))
    files = sorted((tmp_path / "f").glob("*.png"))
    assert stats.saved == len(files) == 4
    assert cv2.imread(str(files[0])).shape[:2] == (60, 80)


def _project_with_frames(tmp_path, n=30, task="detect"):
    p = Project.create(tmp_path, "My Project", task=task, classes=["car", "person"])
    for i in range(n):
        cv2.imwrite(str(p.images_dir / f"f_{i:04d}.jpg"), np.zeros((50, 100, 3), np.uint8))
        if i < n - 3:  # last 3 unlabeled
            text = "" if i % 10 == 0 else f"{i % 2} 0.5 0.5 0.2 0.2\n"
            (p.label_path(p.images_dir / f"f_{i:04d}.jpg")).write_text(text)
    return p


def test_project_persistence(tmp_path):
    p = Project.create(tmp_path, "Pose test", task="pose", classes=["person"])
    q = Project.load(p.root)
    assert q.task == "pose" and q.classes == ["person"] and len(q.keypoints.names) == 17


def test_build_dataset_split(tmp_path):
    p = _project_with_frames(tmp_path)
    r = build_dataset(p, BuildSettings(val_ratio=0.2, block_size=5, seed=1))
    assert r.train + r.val == 27
    assert r.skipped_unlabeled == 3
    assert 5 <= r.val <= 10
    train = {f.name for f in (p.dataset_dir / "images" / "train").iterdir()}
    val = {f.name for f in (p.dataset_dir / "images" / "val").iterdir()}
    assert not train & val
    y = r.data_yaml.read_text()
    assert "train: images/train" in y and '0: "car"' in y and "nc: 2" in y


def test_build_dataset_pose_yaml(tmp_path):
    p = Project.create(tmp_path, "pose", task="pose", classes=["person"])
    cv2.imwrite(str(p.images_dir / "a.jpg"), np.zeros((10, 10, 3), np.uint8))
    p.label_path(p.images_dir / "a.jpg").write_text("0 0.5 0.5 0.5 0.5 " + "0 0 0 " * 17 + "\n")
    r = build_dataset(p, BuildSettings())
    y = r.data_yaml.read_text()
    assert "kpt_shape: [17, 3]" in y and "flip_idx: [0, 2, 1, 4, 3" in y
    assert r.val == r.train == 1  # tiny dataset reuses train for val


def test_build_dataset_loads_with_ultralytics_yaml_parser(tmp_path):
    yaml = pytest.importorskip("yaml")
    p = _project_with_frames(tmp_path)
    r = build_dataset(p, BuildSettings())
    data = yaml.safe_load(r.data_yaml.read_text())
    assert data["names"] == {0: "car", 1: "person"}


def test_remove_class(tmp_path):
    p = _project_with_frames(tmp_path, n=4)
    lbl = p.label_path(p.images_dir / "f_0001.jpg")
    lbl.write_text("0 0.5 0.5 0.1 0.1\n1 0.5 0.5 0.1 0.1\n")
    assert remove_class_from_labels(p.labels_dir, 0) >= 1
    assert lbl.read_text() == "0 0.5 0.5 0.1 0.1\n"


def test_label_sizes_scans_folder(tmp_path):
    from weightmaker.annotate.project import Project
    p = Project.create(tmp_path, "sizes")
    (p.labels_dir / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    (p.labels_dir / "b.txt").write_text("")
    (p.labels_dir / "notes.md").write_text("x")
    sizes = p.label_sizes()
    assert set(sizes) == {"a", "b"} and sizes["a"] > 0 and sizes["b"] == 0


def test_build_dataset_drops_bad_label_lines(tmp_path):
    p = _project_with_frames(tmp_path, n=4)  # classes: car, person
    imgs = p.images()
    p.label_path(imgs[0]).write_text("0 0.5 0.5 0.1 0.1\ngarbage line\n7 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    p.label_path(imgs[1]).write_text("oops\n", encoding="utf-8")  # only broken lines
    p.label_path(imgs[2]).write_text("1 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    p.label_path(imgs[3]).write_text("", encoding="utf-8")
    r = build_dataset(p, BuildSettings(val_ratio=0))
    assert r.bad_lines == 2 and r.unknown_class_lines == 1
    assert sorted(r.problem_files) == sorted([p.label_path(imgs[0]).name, p.label_path(imgs[1]).name])
    # the all-broken frame is left out rather than trained on as "no objects"
    built = {f.stem for f in (p.dataset_dir / "images" / "train").iterdir()}
    assert imgs[1].stem not in built and imgs[0].stem in built and r.background == 1
    cleaned = (p.dataset_dir / "labels" / "train" / p.label_path(imgs[0]).name).read_text(encoding="utf-8")
    assert cleaned == "0 0.5 0.5 0.1 0.1\n"
    assert r.instances == {0: 1, 1: 1}
    # the user's own label file is untouched
    assert "garbage" in p.label_path(imgs[0]).read_text(encoding="utf-8")


def test_build_dataset_replaces_read_only_files(tmp_path):
    import os
    import stat
    p = _project_with_frames(tmp_path, n=4)
    build_dataset(p, BuildSettings())
    f = next((p.dataset_dir / "labels" / "train").iterdir())
    os.chmod(f, stat.S_IREAD)
    r = build_dataset(p, BuildSettings())
    assert r.data_yaml.exists()


def test_remove_class_keeps_malformed_lines(tmp_path):
    p = _project_with_frames(tmp_path, n=4)
    lbl = p.label_path(p.images_dir / "f_0001.jpg")
    lbl.write_text("0 0.5 0.5 0.1 0.1\nbad line\n1 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    assert remove_class_from_labels(p.labels_dir, 0) >= 1
    assert lbl.read_text(encoding="utf-8") == "bad line\n0 0.5 0.5 0.1 0.1\n"


def test_build_dataset_explains_locked_files(tmp_path, monkeypatch):
    import os
    p = _project_with_frames(tmp_path, n=4)
    build_dataset(p, BuildSettings())

    def locked(path, *a, **k):
        raise PermissionError(13, "The process cannot access the file", str(path))

    monkeypatch.setattr(os, "unlink", locked)
    with pytest.raises(OSError, match="Stop any training run"):
        build_dataset(p, BuildSettings())


def test_build_dataset_small_project_never_empties_train(tmp_path):
    p = _project_with_frames(tmp_path, n=5)  # 2 labeled frames, fewer than one block
    r = build_dataset(p, BuildSettings(val_ratio=0.2, block_size=10))
    assert r.train == 2 and r.val == 2
    assert any((p.dataset_dir / "images" / "train").iterdir())
