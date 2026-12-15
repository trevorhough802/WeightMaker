import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from weightmaker.annotate.project import Project  # noqa: E402


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path_factory.mktemp("settings")))
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path_factory.mktemp("settings")))
    return QApplication.instance() or QApplication([])


def _screen(canvas, x, y) -> QPoint:
    p = canvas.to_screen(x, y)
    return QPoint(round(p.x()), round(p.y()))


def _project(tmp_path, task):
    p = Project.create(tmp_path, "gui", task=task, classes=["car", "person"])
    for i in range(3):
        cv2.imwrite(str(p.images_dir / f"f_{i}.jpg"), np.full((200, 400, 3), 60 * i, np.uint8))
    return p


def test_draw_box_and_save(app, tmp_path):
    from weightmaker.app import MainWindow

    win = MainWindow()
    win.resize(1400, 900)
    win.show()
    p = _project(tmp_path, "detect")
    win.set_project(p)
    tab = win.annotate_tab
    c = tab.canvas
    c.resize(800, 400)
    c.fit()
    tab.set_tool("box")
    QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, _screen(c, 50, 40))
    QTest.mouseMove(c, _screen(c, 150, 120))
    QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, _screen(c, 150, 120))
    assert len(c.anns) == 1
    tab._pick_class(1)  # key "2": change class of selected box
    tab.save_current()
    line = p.label_path(p.images()[0]).read_text().split()
    assert line[0] == "1"
    assert float(line[3]) == pytest.approx(0.25, abs=0.01)
    # next frame, copy previous, mark empty
    tab.next_image()
    assert tab.index == 1
    tab.copy_previous()
    assert len(c.anns) == 1
    c.undo()
    assert len(c.anns) == 0
    tab.mark_empty()
    assert p.label_path(p.images()[1]).read_text() == ""
    win.dataset_tab.build()
    assert (p.dataset_dir / "data.yaml").exists()
    win.close()


def test_polygon_and_pose(app, tmp_path):
    from weightmaker.gui.annotate_tab import AnnotateTab

    tab = AnnotateTab()
    tab.resize(1400, 800)
    tab.show()
    p = _project(tmp_path, "segment")
    tab.open_project(p)
    c = tab.canvas
    tab.set_tool("poly")
    for x, y in ((10, 10), (100, 10), (100, 100)):
        QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, _screen(c, x, y))
    QTest.keyClick(c, Qt.Key_Return)
    assert len(c.anns) == 1 and len(c.anns[0].poly) == 3
    tab.save_current()
    assert len(p.label_path(p.images()[0]).read_text().split()) == 7



def test_pose_keypoint_entry(app, tmp_path):
    from weightmaker.gui.annotate_tab import AnnotateTab

    tab = AnnotateTab()
    tab.resize(1400, 800)
    tab.show()
    p = _project(tmp_path, "pose")
    p.keypoints.names = ["head", "left_hand", "right_hand"]
    p.keypoints.skeleton = [[0, 1], [0, 2]]
    tab.open_project(p)
    c = tab.canvas
    tab.set_tool("pose")
    QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, _screen(c, 50, 20))
    QTest.mouseMove(c, _screen(c, 200, 180))
    QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, _screen(c, 200, 180))
    QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, _screen(c, 120, 30))
    QTest.mouseClick(c, Qt.LeftButton, Qt.ShiftModifier, _screen(c, 60, 100))
    QTest.mouseClick(c, Qt.RightButton, Qt.NoModifier, _screen(c, 0, 0))
    a = c.anns[0]
    assert [k[2] for k in a.kpts] == [2, 1, 0]
    tab.save_current()
    parts = p.label_path(p.images()[0]).read_text().split()
    assert len(parts) == 5 + 9 and parts[-1] == "0" and parts[7] == "2"
    c.grab().save(str(tmp_path / "pose.png"))


def test_theme_and_navigation(app, tmp_path):
    from weightmaker.app import MainWindow
    from weightmaker.gui import icons, theme

    for mode in ("light", "dark"):
        theme.apply_theme(app, mode)
        assert theme.is_dark() == (mode == "dark")
        assert app.styleSheet()
    for name in icons.names():  # every icon renders without errors
        assert not icons.icon(name).pixmap(20, 20).isNull()
    win = MainWindow()
    win.show()
    p = _project(tmp_path, "detect")
    win.set_project(p)
    assert win.page_count() == len(win.nav) >= 3
    win.set_page(2, animate=False)
    assert win.current_tab() is win.dataset_tab and win.nav[2].isChecked()
    assert win.nav[1].badge.text() == "0/3"
    win.set_appearance("light")
    assert not theme.is_dark()
    win.close()


def test_shortcut_key_strip(app, tmp_path):
    from weightmaker.app import MainWindow
    from weightmaker.gui.keystrip import KeyStrip

    win = MainWindow()
    win.show()
    strips = [page.keys for _k, _t, page in win.pages]
    assert all(isinstance(s, KeyStrip) for s in strips)
    annotate = next(page.keys for key, _t, page in win.pages if key == "annotate")
    assert any(text == "Box" for _keys, text in annotate.entries)
    win.set_shortcut_key_visible(False)
    assert all(s.isHidden() for s in strips)
    win.set_shortcut_key_visible(True)
    assert not any(s.isHidden() for s in strips)
    win.close()


class _FakeProc:
    """Stands in for the training QProcess: hands out output in arbitrary chunks."""

    def __init__(self):
        self.chunks: list[bytes] = []

    def readAllStandardOutput(self):
        return self.chunks.pop(0) if self.chunks else b""


def test_train_log_reassembles_split_lines(app, monkeypatch):
    from PySide6.QtCore import QProcess
    from PySide6.QtWidgets import QMessageBox

    from weightmaker.gui.train_tab import TrainTab

    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: shown.append(("info", a[2])))
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: shown.append(("critical", a[2])))
    tab = TrainTab()
    tab.proc = _FakeProc()
    event = b'@@exported {"path": "C:/runs/train/weights/best.onnx", "size_mb": 9.5}\n'
    text = "Ultralytics 8.4 \u2713 caf\u00e9\r\n".encode("utf-8")
    stream = text + event
    # split mid-event and in the middle of a two-byte UTF-8 character
    cut1, cut2 = text.index("\u00e9".encode()) + 1, len(text) + 20
    tab.proc.chunks = [stream[:cut1], stream[cut1:cut2], stream[cut2:]]
    for _ in range(3):
        tab._read()
    assert tab.last_onnx == "C:/runs/train/weights/best.onnx"
    assert "caf\u00e9" in tab.log.toPlainText()
    tab._finished(0, QProcess.ExitStatus.NormalExit)
    assert shown[-1][0] == "info" and "best.onnx" in shown[-1][1]

    # a crash without an @@error event is reported, not silently ignored
    tab._out_buf, tab._last_error = b"", ""
    tab.proc.chunks = [b"Traceback (most recent call last):\n  boom"]
    tab._finished(1, QProcess.ExitStatus.NormalExit)
    assert shown[-1][0] == "critical" and "code 1" in shown[-1][1]
    assert "boom" in tab.log.toPlainText()  # unterminated last line is flushed

    # pressing Stop is not an error
    n = len(shown)
    tab._stopped = True
    tab._finished(1, QProcess.ExitStatus.CrashExit)
    assert len(shown) == n and tab.status.text() == "Stopped."


def test_failed_download_offers_ytdlp_update(app, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from weightmaker.gui.video_tab import VideoTab

    asked, warned = [], []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: asked.append(a[2]) or QMessageBox.StandardButton.No)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warned.append(a[2]))
    tab = VideoTab()
    tab._download_failed = True
    tab._on_failed("ERROR: [youtube] abc: Requested format is not available\n\nTraceback ...")
    assert len(asked) == 1 and "yt-dlp" in asked[0] and "Requested format" in asked[0]
    assert not warned  # declining downloads nothing
    tab._download_failed = False
    tab._on_failed("Could not open video\n\nTraceback ...")
    assert len(asked) == 1 and warned == ["Could not open video"]


def test_ensure_model_download_failure_is_reported_and_cleaned_up(tmp_path, monkeypatch):
    import sys
    import types
    from pathlib import Path

    from PySide6.QtWidgets import QMessageBox

    from weightmaker.annotate import assist

    monkeypatch.setattr(assist, "models_dir", lambda: tmp_path)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: warnings.append(a[2])))

    def failing_download(path):
        Path(path).write_bytes(b"partial")  # half a file, then the connection drops
        raise ConnectionError("Connection reset by peer")

    fake = types.ModuleType("ultralytics.utils.downloads")
    fake.attempt_download_asset = failing_download
    for name in ("ultralytics", "ultralytics.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "ultralytics.utils.downloads", fake)

    assert assist.ensure_model("yolo26l.pt") is None
    assert not (tmp_path / "yolo26l.pt").exists()
    assert warnings and "Connection reset" in warnings[0]


def test_unreadable_frame_does_not_receive_previous_shapes(app, tmp_path):
    from weightmaker.annotate.labels import Annotation
    from weightmaker.gui.annotate_tab import AnnotateTab

    p = _project(tmp_path, "detect")
    bad = p.images()[1]
    bad.write_bytes(b"not a jpeg")  # damaged / half-written frame
    tab = AnnotateTab()
    tab.open_project(p)
    tab.frame_list.setCurrentRow(0)
    tab.canvas.add_annotations([Annotation(0, "box", box=[10, 10, 100, 100])])
    tab.save_current()
    tab.frame_list.setCurrentRow(1)
    assert tab.index == 1 and tab.canvas.pixmap is None and tab.canvas.anns == []
    # Edits and "No objects" must not create a label file for the unreadable frame.
    tab._dirty = True
    tab.save_current()
    tab.copy_previous()
    assert not p.label_path(bad).exists()
    tab.mark_empty()
    assert not p.label_path(bad).exists()
    assert tab.index == 2
    assert p.label_path(p.images()[0]).read_text().startswith("0 ")


def test_remove_augmented_copies_reports_locked_files(app, dataset_factory, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from weightmaker.augment.pipeline import AugmentConfig, aug_root, augment_dataset
    from weightmaker.gui import augment_tab

    root = dataset_factory("detect")
    augment_dataset(root, AugmentConfig(copies_per_image=1, seed=1))
    tab = augment_tab.AugmentTab()
    tab.load(str(root / "data.yaml"))
    warned, info = [], []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warned.append(a[2]))
    monkeypatch.setattr(QMessageBox, "information", lambda *a: info.append(a[2]))

    def locked(_info):
        raise OSError("Could not remove the folder x: y is in use or protected.")

    monkeypatch.setattr(augment_tab, "remove_augmented", locked)
    tab.remove()  # must not raise out of the Qt slot
    assert warned and "in use" in warned[0] and not info
    assert aug_root(tab.info).exists()
