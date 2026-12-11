"""Main window."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QColor, QKeySequence, QPalette
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox, QTabWidget

from weightmaker.version import __version__
from weightmaker.annotate.project import Project
from weightmaker.gui.annotate_tab import AnnotateTab
from weightmaker.gui.dataset_tab import DatasetTab, open_folder
from weightmaker.gui.update import UpdateManager
from weightmaker.gui.video_tab import VideoTab, default_base_dir

SHORTCUTS = """<b>Annotate tab</b><br>
V select · B box · P polygon · K pose · S smart segment (SAM)<br>
A / D previous / next frame · C copy labels from previous frame · E mark frame empty<br>
1–9 pick class (also changes the selected shape) · Ctrl+L auto-label<br>
Ctrl+Z / Ctrl+Y undo / redo · Delete or Backspace remove shape · Esc cancel · F fit image<br>
Mouse wheel zoom · middle-drag or Space+drag pan<br><br>
<b>Polygons</b>: click points, click the first point or Enter to close; double-click an edge (Select tool) to
add a point; right-click a point to remove it.<br>
<b>Pose</b>: drag the box, then click keypoints in order. Shift+click = occluded, right-click or N = not visible,
Backspace = undo last keypoint. With Select, right-click a keypoint to cycle visible/occluded/unlabeled.<br>
<b>Smart segment</b>: left-click the object, right-click background to exclude, or drag a box; Enter keeps it."""


def _optional_tab(module: str, cls: str):
    """Tabs provided by the training side of the app, when installed."""
    try:
        mod = __import__(module, fromlist=[cls])
        return getattr(mod, cls)
    except Exception:
        return None


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"WeightMaker {__version__}")
        self.resize(1500, 900)
        self.settings = QSettings("WeightMaker", "WeightMaker")
        self.project: Project | None = None

        self.tabs = QTabWidget()
        self.video_tab = VideoTab()
        self.annotate_tab = AnnotateTab()
        self.dataset_tab = DatasetTab()
        self.tabs.addTab(self.video_tab, "1. Video → frames")
        self.tabs.addTab(self.annotate_tab, "2. Annotate")
        self.tabs.addTab(self.dataset_tab, "3. Dataset")
        self.extra_tabs = []
        for module, cls, title in (("weightmaker.gui.augment_tab", "AugmentTab", "4. Augment"),
                                   ("weightmaker.gui.train_tab", "TrainTab", "5. Train && export ONNX")):
            klass = _optional_tab(module, cls)
            if klass is not None:
                tab = klass(self)
                self.tabs.addTab(tab, title)
                self.extra_tabs.append(tab)
        # Augment tab hands its augmented data.yaml straight to the Train tab.
        aug = next((t for t in self.extra_tabs if type(t).__name__ == "AugmentTab"), None)
        train = next((t for t in self.extra_tabs if type(t).__name__ == "TrainTab"), None)
        if aug is not None and train is not None and hasattr(aug, "dataset_ready") and hasattr(train, "set_dataset"):
            aug.dataset_ready.connect(lambda path: train.set_dataset(path))
        self.setCentralWidget(self.tabs)
        self.tabs.currentChanged.connect(self._tab_changed)

        self.video_tab.project_ready.connect(self._frames_ready)
        self.dataset_tab.dataset_built.connect(self._dataset_built)

        m = self.menuBar().addMenu("&File")
        for text, key, slot in (("Open project…", QKeySequence.Open, self.open_project_dialog),
                                ("Show project folder", None, self._show_folder),
                                ("Quit", QKeySequence.Quit, self.close)):
            act = QAction(text, self)
            if key:
                act.setShortcut(key)
            act.triggered.connect(slot)
            m.addAction(act)
        h = self.menuBar().addMenu("&Help")
        act = QAction("Keyboard shortcuts", self)
        act.setShortcut("F1")
        act.triggered.connect(lambda: QMessageBox.information(self, "Shortcuts", SHORTCUTS))
        h.addAction(act)
        self.updates = UpdateManager(self)
        h.addSeparator()
        act = QAction("Check for updates…", self)
        act.triggered.connect(lambda: self.updates.check(manual=True))
        h.addAction(act)
        act = QAction("Check for updates automatically", self)
        act.setCheckable(True)
        act.setChecked(self.updates.auto_check)
        act.toggled.connect(self.updates.set_auto_check)
        h.addAction(act)
        act = QAction(f"About WeightMaker {__version__}", self)
        act.triggered.connect(lambda: QMessageBox.about(
            self, "About WeightMaker", f"WeightMaker {__version__}<br>"
            '<a href="https://github.com/trevorhough802/WeightMaker/releases">Releases on GitHub</a>'))
        h.addAction(act)
        self.statusBar().showMessage("Create a project in the Video tab, or File → Open project.")

        last = self.settings.value("last_project", "")
        if last and (Path(last) / "project.json").exists():
            try:
                self.set_project(Project.load(last))
            except Exception:
                pass

    def set_project(self, project: Project) -> None:
        self.project = project
        self.settings.setValue("last_project", str(project.root))
        self.annotate_tab.open_project(project)
        self.dataset_tab.open_project(project)
        for tab in self.extra_tabs:
            for name in ("set_project", "open_project"):
                if hasattr(tab, name):
                    getattr(tab, name)(project)
                    break
        self.setWindowTitle(f"WeightMaker {__version__} — {project.name}")
        self.statusBar().showMessage(f"Project: {project.root}")

    def open_project_dialog(self) -> None:
        start = self.settings.value("base_dir", default_base_dir())
        d = QFileDialog.getExistingDirectory(self, "Open a WeightMaker project folder", start)
        if not d:
            return
        if not (Path(d) / "project.json").exists():
            QMessageBox.warning(self, "Open project", "That folder has no project.json. Pick a project folder.")
            return
        self.set_project(Project.load(d))
        self.tabs.setCurrentWidget(self.annotate_tab)

    def _show_folder(self) -> None:
        if self.project:
            open_folder(self.project.root)

    def _frames_ready(self, project: Project) -> None:
        self.set_project(project)
        self.tabs.setCurrentWidget(self.annotate_tab)

    def _dataset_built(self, data_yaml) -> None:
        for tab in self.extra_tabs:
            if hasattr(tab, "set_dataset"):
                tab.set_dataset(data_yaml)
        self.statusBar().showMessage(f"Dataset ready: {data_yaml}")

    def _tab_changed(self, _i: int) -> None:
        self.annotate_tab.save_current()

    def closeEvent(self, ev) -> None:
        self.annotate_tab.save_current()
        super().closeEvent(ev)


def _dark_palette(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    base, alt, text = QColor(37, 37, 40), QColor(48, 48, 52), QColor(230, 230, 230)
    for role, color in ((QPalette.Window, alt), (QPalette.WindowText, text), (QPalette.Base, base),
                        (QPalette.AlternateBase, alt), (QPalette.ToolTipBase, base), (QPalette.ToolTipText, text),
                        (QPalette.Text, text), (QPalette.Button, alt), (QPalette.ButtonText, text),
                        (QPalette.Highlight, QColor(42, 130, 218)), (QPalette.HighlightedText, Qt.black),
                        (QPalette.Link, QColor(90, 170, 255))):
        pal.setColor(role, color)
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor(120, 120, 120))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(120, 120, 120))
    pal.setColor(QPalette.Disabled, QPalette.WindowText, QColor(120, 120, 120))
    app.setPalette(pal)


def main() -> int:
    if sys.platform == "win32":
        try:  # own taskbar icon/grouping instead of python.exe
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("WeightMaker.App")
        except Exception:
            pass
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    app = QApplication(sys.argv)
    app.setApplicationName("WeightMaker")
    _dark_palette(app)
    win = MainWindow()
    win.show()
    if "--updated" in sys.argv:
        win.statusBar().showMessage(f"Updated to WeightMaker {__version__}.", 15000)
    win.updates.start()
    return app.exec()
