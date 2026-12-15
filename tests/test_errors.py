"""Damaged project files, class removal and the error log."""
import json
import os
import sys

import pytest

from weightmaker import errorlog
from weightmaker.annotate.project import Project, remove_class_from_labels


def test_load_damaged_project_json_gives_readable_error(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "project.json").write_text('{"task": "detect", "classes": ["a",', encoding="utf-8")
    with pytest.raises(ValueError, match="damaged"):
        Project.load(root)
    (root / "project.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="does not contain"):
        Project.load(root)
    (root / "project.json").write_text('{"classes": "person"}', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid class"):
        Project.load(root)
    (root / "project.json").write_bytes(b"\xff\xfe\x00garbage\x9c")
    with pytest.raises(ValueError):
        Project.load(root)


def test_load_tolerates_bom_and_odd_values(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    data = {"task": "nonsense", "classes": ["Fußgänger", "", 3], "keypoints": None, "source_url": None}
    (root / "project.json").write_bytes(b"\xef\xbb\xbf" + json.dumps(data).encode("utf-8"))  # Notepad BOM
    p = Project.load(root)
    assert p.task == "detect"
    assert p.classes == ["Fußgänger", "3"]
    assert p.keypoints.names == [] and p.source_url == ""
    p.save()
    assert Project.load(root).classes == ["Fußgänger", "3"]
    assert not [f for f in os.listdir(root) if f.endswith(".tmp")]


def test_remove_class_only_rewrites_changed_files(tmp_path):
    p = Project.create(tmp_path, "p", classes=["a", "b", "c"])
    untouched = p.labels_dir / "keep.txt"
    untouched.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    changed = p.labels_dir / "change.txt"
    changed.write_text("1 0.5 0.5 0.1 0.1\n2 0.4 0.4 0.1 0.1\n", encoding="utf-8")
    old = untouched.stat().st_mtime_ns
    os.utime(untouched, ns=(old - 10**9, old - 10**9))
    before = untouched.stat().st_mtime_ns
    assert remove_class_from_labels(p.labels_dir, 1) == 1
    assert untouched.stat().st_mtime_ns == before
    assert changed.read_text(encoding="utf-8") == "1 0.4 0.4 0.1 0.1\n"
    assert sorted(f.name for f in p.labels_dir.iterdir()) == ["change.txt", "keep.txt"]


def test_error_hook_logs_and_notifies_once(tmp_path, monkeypatch):
    seen = []
    hook = errorlog.make_hook(lambda summary, path: seen.append((summary, path)), where=tmp_path)
    monkeypatch.setattr(sys, "stderr", None)  # pythonw.exe has no stderr
    try:
        raise RuntimeError("boom in a slot")
    except RuntimeError:
        hook(*sys.exc_info())
    log = tmp_path / "errors.log"
    text = log.read_text(encoding="utf-8")
    assert "RuntimeError: boom in a slot" in text and "WeightMaker" in text
    assert seen == [("RuntimeError: boom in a slot", log)]


def test_error_log_rotates(tmp_path, monkeypatch):
    monkeypatch.setattr(errorlog, "MAX_LOG_BYTES", 100)
    (tmp_path / "errors.log").write_text("x" * 200, encoding="utf-8")
    try:
        raise ValueError("again")
    except ValueError:
        assert errorlog.write_error(*sys.exc_info(), where=tmp_path) == tmp_path / "errors.log"
    assert (tmp_path / "errors.log.1").stat().st_size == 200
    assert "again" in (tmp_path / "errors.log").read_text(encoding="utf-8")


def test_install_sets_hook(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(errorlog, "_crash_file", None)
    old = sys.excepthook
    try:
        errorlog.install()
        assert sys.excepthook is not old
        assert (tmp_path / "WeightMaker" / "logs" / "crash.log").exists()
    finally:
        sys.excepthook = old
        import faulthandler

        faulthandler.disable()
        if sys.__stderr__ is not None:
            faulthandler.enable(sys.__stderr__)  # give pytest its own handler back
        if errorlog._crash_file:
            errorlog._crash_file.close()
            errorlog._crash_file = None
