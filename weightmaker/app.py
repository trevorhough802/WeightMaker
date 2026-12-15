"""Main window: sidebar navigation, page headers and the five workflow pages."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import (
    QEasingCurve, QPoint, QPointF, QPropertyAnimation, QRectF, QSettings, QSize, Qt, QTimer,
)
from PySide6.QtGui import (
    QAction, QActionGroup, QColor, QFontMetrics, QIcon, QKeySequence, QLinearGradient, QPainter, QPainterPath,
    QPen, QPixmap,
)
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QDialog, QDialogButtonBox, QFileDialog, QFrame, QGraphicsOpacityEffect,
    QGridLayout, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QScrollArea, QStackedWidget,
    QVBoxLayout, QWidget,
)

from weightmaker import errorlog
from weightmaker.version import __version__
from weightmaker.annotate.project import Project
from weightmaker.gui import theme
from weightmaker.gui.annotate_tab import AnnotateTab
from weightmaker.gui.dataset_tab import DatasetTab, open_folder
from weightmaker.gui.icons import icon
from weightmaker.gui.keystrip import KeyStrip
from weightmaker.gui.update import UpdateManager
from weightmaker.gui.video_tab import VideoTab, default_base_dir

# (section, [(keys, description)])
SHORTCUT_TABLE = [
    ("Tools", [("V", "Select and edit shapes"), ("B", "Box"), ("P", "Polygon"), ("K", "Pose keypoints"),
               ("S", "Smart segment (SAM)")]),
    ("Frames", [("A  /  D", "Previous / next frame"), ("C", "Copy labels from the previous frame"),
                ("E", "Mark frame empty (background)"), ("1 – 9", "Pick class (also changes the selected shape)"),
                ("Ctrl+L", "Auto-label with a model")]),
    ("Editing", [("Ctrl+Z  /  Ctrl+Y", "Undo / redo"), ("Delete", "Remove the selected shape"),
                 ("Esc", "Cancel the shape being drawn"), ("F", "Fit image to the window"),
                 ("Wheel  /  Space+drag", "Zoom / pan")]),
    ("Polygons", [("Click", "Add a point; click the first point or press Enter to close"),
                  ("Double-click edge", "Insert a point (Select tool)"), ("Right-click point", "Remove it")]),
    ("Pose", [("Drag", "Draw the box, then click keypoints in order"), ("Shift+click", "Occluded keypoint"),
              ("Right-click  /  N", "Keypoint not visible"), ("Backspace", "Undo the last keypoint")]),
    ("Smart segment", [("Click", "Include the object"), ("Right-click", "Exclude background"),
                       ("Drag", "Segment inside a box"), ("Enter", "Keep the mask")]),
    ("App", [("Ctrl+1 … Ctrl+5", "Go to a workflow step"), ("Ctrl+O", "Open a project"),
             ("F1", "This list")]),
]
# Kept for anything that still shows the plain-text list.
SHORTCUTS = "<br>".join(f"<b>{sec}</b>: " + " · ".join(f"{k} {d}" for k, d in rows) for sec, rows in SHORTCUT_TABLE)

PAGES = [  # key, nav label, title, subtitle, icon
    ("video", "Import Video", "Import Video",
     "Create a project folder, download a video and extract the frames you want to label.", "film"),
    ("annotate", "Annotate", "Annotate",
     "Draw boxes, polygons and keypoints, or let a model propose labels for you to review.", "annotate"),
    ("dataset", "Dataset", "Build Dataset",
     "Split labeled frames into training and validation sets and write data.yaml.", "layers"),
    ("augment", "Augment", "Augment",
     "Add weather, lighting and camera variations so the model copes with new surroundings.", "sparkles"),
    ("train", "Train && Export", "Train & Export",
     "Train a YOLO model on your GPU and export it to ONNX.", "chip"),
]


def _optional_tab(module: str, cls: str):
    """Tabs provided by the training side of the app, when installed."""
    try:
        mod = __import__(module, fromlist=[cls])
        return getattr(mod, cls)
    except Exception:
        return None


def app_logo(size: int = 256) -> QPixmap:
    """The WeightMaker mark: a gradient squircle with a detection box and keypoint."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    s = size / 24.0
    r = QRectF(1 * s, 1 * s, 22 * s, 22 * s)
    g = QLinearGradient(r.topLeft(), r.bottomRight())
    g.setColorAt(0, QColor("#2D9CFF"))
    g.setColorAt(1, QColor("#5E5CE6"))
    path = QPainterPath()
    path.addRoundedRect(r, 5.4 * s, 5.4 * s)
    p.fillPath(path, g)
    pen = QPen(QColor(255, 255, 255), 1.9 * s, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
               Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    a, b, ln = 6.3 * s, 17.7 * s, 3.3 * s
    for (x, y, dx, dy) in ((a, a, 1, 1), (b, a, -1, 1), (a, b, 1, -1), (b, b, -1, -1)):
        p.drawLine(QPointF(x, y), QPointF(x + dx * ln, y))
        p.drawLine(QPointF(x, y), QPointF(x, y + dy * ln))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(255, 255, 255))
    p.drawEllipse(QPointF(12 * s, 12 * s), 2.3 * s, 2.3 * s)
    p.end()
    return pm


def app_icon() -> QIcon:
    ic = QIcon()
    for sz in (16, 24, 32, 48, 64, 128, 256):
        ic.addPixmap(app_logo(sz))
    return ic


class NavItem(QPushButton):
    """Sidebar entry: icon, label and a small right-aligned badge."""

    def __init__(self, text: str, icon_name: str, parent=None) -> None:
        super().__init__(text, parent)
        self.setObjectName("NavItem")
        self.setCheckable(True)
        self.setIcon(icon(icon_name))
        self.setIconSize(QSize(18, 18))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 10, 0)
        lay.addStretch(1)
        self.badge = QLabel("")
        self.badge.setObjectName("NavBadge")
        self.badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        lay.addWidget(self.badge)

    def set_badge(self, text: str, done: bool = False) -> None:
        self.badge.setText(text)
        self.badge.setProperty("state", "done" if done else "")
        self.badge.style().unpolish(self.badge)
        self.badge.style().polish(self.badge)


class Segmented(QFrame):
    """A small segmented control of icon buttons (used for Appearance)."""

    def __init__(self, options: list[tuple[str, str, str]], current: str, on_change, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Segmented")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        self.group = QButtonGroup(self)
        self.buttons: dict[str, QPushButton] = {}
        for key, icon_name, tip in options:
            b = QPushButton()
            theme.set_role(b, "segment")
            b.setCheckable(True)
            b.setIcon(icon(icon_name))
            b.setIconSize(QSize(15, 15))
            b.setToolTip(tip)
            b.setChecked(key == current)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: on_change(k))
            self.group.addButton(b)
            lay.addWidget(b, 1)
            self.buttons[key] = b

    def set_current(self, key: str) -> None:
        if key in self.buttons:
            self.buttons[key].setChecked(True)


class Page(QWidget):
    """A workflow page: large title, one-line description and the tab's own content."""

    def __init__(self, title: str, subtitle: str, content: QWidget, compact: bool = False,
                 keys: KeyStrip | None = None, parent=None) -> None:
        super().__init__(parent)
        self.content = content
        header = QWidget()
        header.setObjectName("PageHeader")
        hl = QVBoxLayout(header)
        hl.setContentsMargins(28, 18 if compact else 22, 28, 14 if compact else 16)
        hl.setSpacing(2)
        t = QLabel(title)
        theme.set_role(t, "title")
        s = QLabel(subtitle)
        theme.set_role(s, "subtitle")
        s.setWordWrap(True)
        hl.addWidget(t)
        hl.addWidget(s)
        body = QWidget()
        bl = QVBoxLayout(body)
        m = 14 if compact else 22
        bl.setContentsMargins(m + 4, m - 4 if compact else m - 6, m + 4, m - 4)
        bl.addWidget(content)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(header)
        if compact:
            lay.addWidget(body, 1)
        else:  # long forms scroll instead of squashing on small screens
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setWidget(body)
            lay.addWidget(scroll, 1)
        self.keys = keys
        if keys is not None:
            lay.addWidget(keys)


class Toast(QFrame):
    """Brief confirmation that floats above the content and fades away."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("Toast")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 9, 16, 9)
        lay.setSpacing(9)
        self.ico = QLabel()
        self.text = QLabel()
        lay.addWidget(self.ico)
        lay.addWidget(self.text)
        self.effect = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self.effect)
        self.anim = QPropertyAnimation(self.effect, b"opacity", self)
        self.anim.setDuration(220)
        self.anim.finished.connect(lambda: self.anim.endValue() == 0.0 and self.hide())
        self.timer = QTimer(self, singleShot=True)
        self.timer.timeout.connect(self._fade_out)
        self.hide()

    def show_message(self, text: str, kind: str = "success", ms: int = 3800) -> None:
        t = theme.tokens()
        name, col = {"success": ("check", t["success"]), "info": ("info", t["accent"]),
                     "error": ("x", t["danger"])}.get(kind, ("info", t["accent"]))
        self.ico.setPixmap(icon(name, {"success": "success", "error": "danger"}.get(kind, "accent")).pixmap(16, 16))
        self.text.setText(text)
        self.setStyleSheet(
            f"#Toast {{ background: {t['card']}; border: 1px solid {t['border']}; border-left: 3px solid {col};"
            f" border-radius: 10px; }} #Toast QLabel {{ background: transparent; font-size: 13px; }}")
        self.adjustSize()
        self.reposition()
        self.raise_()
        self.show()
        self.anim.stop()
        self.anim.setStartValue(self.effect.opacity() if self.isVisible() else 0.0)
        self.anim.setEndValue(1.0)
        self.anim.start()
        self.timer.start(ms)

    def reposition(self) -> None:
        p = self.parentWidget()
        self.move(QPoint((p.width() - self.width()) // 2, p.height() - self.height() - 24))

    def _fade_out(self) -> None:
        self.anim.stop()
        self.anim.setStartValue(1.0)
        self.anim.setEndValue(0.0)
        self.anim.start()


class ShortcutsDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Keyboard shortcuts")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 16)
        lay.setSpacing(12)
        title = QLabel("Keyboard shortcuts")
        theme.set_role(title, "title")
        lay.addWidget(title)
        cols = QHBoxLayout()
        cols.setSpacing(28)
        half = (len(SHORTCUT_TABLE) + 1) // 2
        for chunk in (SHORTCUT_TABLE[:half], SHORTCUT_TABLE[half:]):
            g = QGridLayout()
            g.setHorizontalSpacing(14)
            g.setVerticalSpacing(5)
            r = 0
            for sec, rows in chunk:
                h = QLabel(sec.upper())
                theme.set_role(h, "section")
                g.addWidget(h, r, 0, 1, 2)
                r += 1
                for keys, desc in rows:
                    k = QLabel(keys)
                    k.setStyleSheet(f"font-family: '{theme.mono_font_family()}'; font-size: 12px;"
                                    f"color: {theme.tokens()['accent']};")
                    d = QLabel(desc)
                    g.addWidget(k, r, 0, Qt.AlignmentFlag.AlignTop)
                    g.addWidget(d, r, 1)
                    r += 1
                g.setRowMinimumHeight(r, 10)
                r += 1
            g.setRowStretch(r, 1)
            cols.addLayout(g)
        lay.addLayout(cols)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("WeightMaker")
        self.setWindowIcon(app_icon())
        self.resize(1500, 920)
        self.setMinimumSize(1100, 700)
        self.settings = QSettings("WeightMaker", "WeightMaker")
        self.project: Project | None = None
        self._close_confirmed = False  # set when the user already agreed to stop running jobs

        self.video_tab = VideoTab()
        self.annotate_tab = AnnotateTab()
        self.dataset_tab = DatasetTab()
        tabs: dict[str, QWidget] = {"video": self.video_tab, "annotate": self.annotate_tab,
                                    "dataset": self.dataset_tab}
        self.extra_tabs = []
        for key, module, cls in (("augment", "weightmaker.gui.augment_tab", "AugmentTab"),
                                 ("train", "weightmaker.gui.train_tab", "TrainTab")):
            klass = _optional_tab(module, cls)
            if klass is not None:
                tab = klass(self)
                tabs[key] = tab
                self.extra_tabs.append(tab)
        # Augment tab hands its augmented data.yaml straight to the Train tab.
        aug, train = tabs.get("augment"), tabs.get("train")
        if aug is not None and train is not None and hasattr(aug, "dataset_ready") and hasattr(train, "set_dataset"):
            aug.dataset_ready.connect(lambda path: train.set_dataset(path))

        # ---- pages
        self.stack = QStackedWidget()
        self.pages: list[tuple[str, QWidget, Page]] = []
        self.nav: list[NavItem] = []
        nav_group = QButtonGroup(self)
        nav_group.setExclusive(True)
        for key, label, title, subtitle, icon_name in PAGES:
            if key not in tabs:
                continue
            strip = KeyStrip(key, self.show_shortcuts)
            strip.setVisible(self.settings.value("show_shortcut_key", True, type=bool))
            page = Page(title, subtitle, tabs[key], compact=key == "annotate", keys=strip)
            self.stack.addWidget(page)
            i = len(self.pages)
            self.pages.append((key, tabs[key], page))
            item = NavItem(label, icon_name)
            item.setToolTip(f"{subtitle}\n(Ctrl+{i + 1})")
            item.clicked.connect(lambda _=False, i=i: self.set_page(i))
            nav_group.addButton(item)
            self.nav.append(item)

        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_sidebar())
        root.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        self.toast = Toast(self.stack)

        self.video_tab.project_ready.connect(self._frames_ready)
        self.dataset_tab.dataset_built.connect(self._dataset_built)
        self._build_menus()
        self.statusBar().setSizeGripEnabled(False)
        self.statusBar().showMessage("Create a project on the Import Video page, or open an existing one.")

        self.set_page(0, animate=False)
        last = self.settings.value("last_project", "")
        if last and (Path(last) / "project.json").exists():
            try:
                self.set_project(Project.load(last))
            except Exception:
                pass

    # ----------------------------------------------------------------- chrome
    def _build_sidebar(self) -> QWidget:
        side = QFrame()
        side.setObjectName("Sidebar")
        side.setFixedWidth(248)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(14, 18, 14, 14)
        lay.setSpacing(4)

        brand = QHBoxLayout()
        brand.setSpacing(10)
        logo = QLabel()
        logo.setPixmap(app_logo(64).scaled(30, 30, Qt.AspectRatioMode.KeepAspectRatio,
                                           Qt.TransformationMode.SmoothTransformation))
        brand.addWidget(logo)
        names = QVBoxLayout()
        names.setSpacing(0)
        n = QLabel("WeightMaker")
        n.setObjectName("AppName")
        v = QLabel(f"Version {__version__}")
        v.setObjectName("AppVersion")
        names.addWidget(n)
        names.addWidget(v)
        brand.addLayout(names, 1)
        lay.addLayout(brand)
        lay.addSpacing(16)

        # project card
        card = QFrame()
        card.setObjectName("ProjectCard")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(12, 10, 10, 10)
        cl.setSpacing(3)
        top = QHBoxLayout()
        top.setSpacing(6)
        self.proj_name = QLabel("No project open")
        self.proj_name.setObjectName("ProjectName")
        self.proj_task = QLabel("")
        theme.set_role(self.proj_task, "badge")
        self.proj_task.hide()
        top.addWidget(self.proj_name, 1)
        top.addWidget(self.proj_task)
        cl.addLayout(top)
        self.proj_path = QLabel("Create one on the Import Video page.")
        self.proj_path.setObjectName("ProjectPath")
        cl.addWidget(self.proj_path)
        btns = QHBoxLayout()
        btns.setSpacing(4)
        btns.setContentsMargins(0, 6, 0, 0)
        open_b = QPushButton("Open…")
        open_b.setIcon(icon("folder-open"))
        open_b.setIconSize(QSize(15, 15))
        open_b.setToolTip("Open a project folder (Ctrl+O)")
        open_b.clicked.connect(self.open_project_dialog)
        self.show_b = QPushButton("Show in folder")
        self.show_b.setIcon(icon("folder"))
        self.show_b.setIconSize(QSize(15, 15))
        self.show_b.setEnabled(False)
        self.show_b.clicked.connect(self._show_folder)
        for b in (open_b, self.show_b):
            theme.set_role(b, "ghost")
            b.setStyleSheet("padding: 4px 6px; font-size: 12px;")
            btns.addWidget(b)
        btns.addStretch(1)
        cl.addLayout(btns)
        lay.addWidget(card)
        lay.addSpacing(14)

        sec = QLabel("WORKFLOW")
        theme.set_role(sec, "section")
        sec.setContentsMargins(8, 0, 0, 4)
        lay.addWidget(sec)
        for item in self.nav:
            lay.addWidget(item)
        lay.addStretch(1)

        ap = QLabel("APPEARANCE")
        theme.set_role(ap, "section")
        ap.setContentsMargins(8, 0, 0, 4)
        lay.addWidget(ap)
        self.appearance = Segmented([("system", "monitor", "Match Windows"), ("light", "sun", "Light"),
                                     ("dark", "moon", "Dark")], theme.mode(), self.set_appearance)
        lay.addWidget(self.appearance)
        lay.addSpacing(8)
        foot = QHBoxLayout()
        foot.setSpacing(2)
        keys = QPushButton("Shortcuts")
        keys.setIcon(icon("keyboard"))
        keys.clicked.connect(self.show_shortcuts)
        upd = QPushButton("Updates")
        upd.setIcon(icon("refresh"))
        upd.setToolTip("Check GitHub for a newer WeightMaker")
        upd.clicked.connect(lambda: self.updates.check(manual=True))
        for b in (keys, upd):
            theme.set_role(b, "ghost")
            b.setIconSize(QSize(15, 15))
            b.setStyleSheet("padding: 5px 8px; font-size: 12px;")
            foot.addWidget(b)
        foot.addStretch(1)
        lay.addLayout(foot)
        return side

    def _build_menus(self) -> None:
        m = self.menuBar().addMenu("&File")
        for text, key, slot in (("Open project…", QKeySequence.Open, self.open_project_dialog),
                                ("Show project folder", None, self._show_folder),
                                ("Quit", QKeySequence.Quit, self.close)):
            act = QAction(text, self)
            if key:
                act.setShortcut(key)
            act.triggered.connect(slot)
            m.addAction(act)
        view = self.menuBar().addMenu("&View")
        for i, (key, *_rest) in enumerate(self.pages):
            act = QAction(self.nav[i].text(), self)
            act.setShortcut(QKeySequence(f"Ctrl+{i + 1}"))
            act.triggered.connect(lambda _=False, i=i: self.set_page(i))
            view.addAction(act)
            self.addAction(act)
        view.addSeparator()
        act = QAction("Show shortcut key", self, checkable=True)
        act.setChecked(self.settings.value("show_shortcut_key", True, type=bool))
        act.setToolTip("The row of keyboard shortcuts at the bottom of each page")
        act.toggled.connect(self.set_shortcut_key_visible)
        view.addAction(act)
        self.shortcut_key_action = act
        appearance = view.addMenu("Appearance")
        grp = QActionGroup(self)
        self.appearance_actions = {}
        for key, text in (("system", "Match Windows"), ("light", "Light"), ("dark", "Dark")):
            act = QAction(text, self, checkable=True)
            act.setChecked(theme.mode() == key)
            act.triggered.connect(lambda _=False, k=key: self.set_appearance(k))
            grp.addAction(act)
            appearance.addAction(act)
            self.appearance_actions[key] = act
        h = self.menuBar().addMenu("&Help")
        act = QAction("Keyboard shortcuts", self)
        act.setShortcut("F1")
        act.triggered.connect(self.show_shortcuts)
        h.addAction(act)
        act = QAction("Show error logs", self)
        act.setToolTip("Folder with errors.log and crash.log, useful when reporting a problem")
        act.triggered.connect(self._show_error_logs)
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
            self, "About WeightMaker", f"<b>WeightMaker {__version__}</b><br>"
            "Turn video into labeled datasets and YOLO models.<br><br>"
            '<a href="https://github.com/trevorhough802/WeightMaker/releases">Releases on GitHub</a>'))
        h.addAction(act)

    def set_appearance(self, mode: str) -> None:
        theme.set_mode(mode)
        self.appearance.set_current(mode)
        if mode in getattr(self, "appearance_actions", {}):
            self.appearance_actions[mode].setChecked(True)
        self.annotate_tab.canvas.update()

    def set_shortcut_key_visible(self, on: bool) -> None:
        self.settings.setValue("show_shortcut_key", on)
        for _k, _t, page in self.pages:
            if page.keys is not None:
                page.keys.setVisible(on)

    def show_shortcuts(self) -> None:
        ShortcutsDialog(self).exec()

    def toast_message(self, text: str, kind: str = "success") -> None:
        self.toast.show_message(text, kind)

    # ----------------------------------------------------------------- pages
    def page_count(self) -> int:
        return len(self.pages)

    def current_tab(self) -> QWidget:
        return self.pages[self.stack.currentIndex()][1]

    def set_page(self, i: int, animate: bool = True) -> None:
        if not 0 <= i < len(self.pages):
            return
        prev = self.stack.currentIndex()
        if prev != i:
            self._tab_changed(i)
        self.stack.setCurrentIndex(i)
        self.nav[i].setChecked(True)
        self._refresh_nav()
        if self.toast.isVisible():
            self.toast.raise_()
        if animate and prev != i:
            page = self.pages[i][2]
            eff = QGraphicsOpacityEffect(page)
            page.setGraphicsEffect(eff)
            anim = QPropertyAnimation(eff, b"opacity", page)
            anim.setDuration(170)
            anim.setStartValue(0.0)
            anim.setEndValue(1.0)
            anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            anim.finished.connect(lambda: page.setGraphicsEffect(None))
            anim.start(QPropertyAnimation.DeletionPolicy.DeleteWhenStopped)

    def show_tab(self, tab: QWidget) -> None:
        for i, (_k, t, _p) in enumerate(self.pages):
            if t is tab:
                self.set_page(i)
                return

    def _refresh_nav(self) -> None:
        badges = {}
        p = self.project
        if p is not None:
            try:
                imgs = p.images()
                labeled = sum(p.label_path(i).exists() for i in imgs)
                badges["video"] = (f"{len(imgs)}", False) if imgs else ("", False)
                badges["annotate"] = (f"{labeled}/{len(imgs)}", bool(imgs) and labeled == len(imgs)) if imgs else ("", False)
                badges["dataset"] = ("Ready", True) if (p.dataset_dir / "data.yaml").exists() else ("", False)
            except OSError:
                pass
        for (key, _t, _p), item in zip(self.pages, self.nav):
            text, done = badges.get(key, ("", False))
            item.set_badge(text, done)

    # --------------------------------------------------------------- project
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
        self.setWindowTitle(f"{project.name} — WeightMaker")
        self.proj_name.setText(project.name)
        self.proj_task.setText(project.task)
        self.proj_task.show()
        fm = QFontMetrics(self.proj_path.font())
        self.proj_path.setText(fm.elidedText(str(project.root), Qt.TextElideMode.ElideMiddle, 200))
        self.proj_path.setToolTip(str(project.root))
        self.show_b.setEnabled(True)
        self._refresh_nav()
        self.statusBar().showMessage(f"Project: {project.root}")

    def open_project_dialog(self) -> None:
        start = self.settings.value("base_dir", default_base_dir())
        d = QFileDialog.getExistingDirectory(self, "Open a WeightMaker project folder", start)
        if not d:
            return
        if not (Path(d) / "project.json").exists():
            QMessageBox.warning(self, "Open project", "That folder has no project.json. Pick a project folder.")
            return
        try:
            project = Project.load(d)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Open project", str(exc))
            return
        self.set_project(project)
        self.show_tab(self.annotate_tab)

    def _show_error_logs(self) -> None:
        d = errorlog.log_dir()
        d.mkdir(parents=True, exist_ok=True)
        open_folder(d)

    def _show_folder(self) -> None:
        if self.project:
            open_folder(self.project.root)

    def _frames_ready(self, project: Project) -> None:
        self.set_project(project)
        self.show_tab(self.annotate_tab)
        self.toast_message(f"{len(project.images())} frames ready to annotate")

    def _dataset_built(self, data_yaml) -> None:
        for tab in self.extra_tabs:
            if hasattr(tab, "set_dataset"):
                tab.set_dataset(data_yaml)
        self._refresh_nav()
        self.statusBar().showMessage(f"Dataset ready: {data_yaml}")
        self.toast_message("Dataset built. Augment and Train now use it.")

    def _tab_changed(self, _i: int) -> None:
        self.annotate_tab.save_current()

    def resizeEvent(self, ev) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(ev)
        if self.toast.isVisible():
            self.toast.reposition()

    def job_tabs(self) -> list[QWidget]:
        """Every page that can run a background job (see gui/jobs.py)."""
        return [self.video_tab, self.annotate_tab, self.dataset_tab, *self.extra_tabs]

    def closeEvent(self, ev) -> None:  # noqa: N802 (Qt API)
        from weightmaker.gui import jobs

        running = jobs.running_jobs(self.job_tabs())
        if running and not self._close_confirmed:
            names = "\n".join(f"\u2022 {n[0].upper()}{n[1:]}" for n in running)
            answer = QMessageBox.question(
                self, "Stop and quit?",
                f"These are still running:\n{names}\n\nQuit WeightMaker and stop them? "
                "A stopped training run can be continued later with 'Resume a run\u2026'.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                ev.ignore()
                return
        self._close_confirmed = False
        if running:
            self.statusBar().showMessage("Stopping background jobs\u2026")
            QApplication.processEvents()
            left = jobs.stop_jobs(self.job_tabs())
            if left:
                # Destroying a running thread would crash the app, so stay open.
                ev.ignore()
                self.statusBar().showMessage(
                    f"Still waiting for {', '.join(left)} to stop. Try closing again in a moment.", 15000)
                return
        self.annotate_tab.save_current()
        super().closeEvent(ev)


def apply_theme(app: QApplication, mode: str | None = None) -> None:
    theme.apply_theme(app, mode)


def main() -> int:
    if sys.platform == "win32":
        try:  # own taskbar icon/grouping instead of python.exe
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("WeightMaker.App")
        except Exception:
            pass
    errorlog.install()
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    app = QApplication(sys.argv)
    app.setApplicationName("WeightMaker")
    app.setWindowIcon(app_icon())
    apply_theme(app)
    win = MainWindow()
    win.show()
    if "--updated" in sys.argv:
        win.statusBar().showMessage(f"Updated to WeightMaker {__version__}.", 15000)
        win.toast_message(f"Updated to WeightMaker {__version__}")
    win.updates.start()
    return app.exec()
