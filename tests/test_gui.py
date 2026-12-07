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
