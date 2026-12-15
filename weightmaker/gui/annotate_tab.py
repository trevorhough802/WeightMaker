"""Annotate tab: frame list, canvas, classes, keypoint schema and model-assisted labeling."""

from __future__ import annotations

import copy
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QImage, QKeySequence, QShortcut
from PySide6.QtGui import QImageReader
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem, QMessageBox,
    QPlainTextEdit, QProgressDialog, QPushButton, QRadioButton, QSplitter, QToolBar, QVBoxLayout, QWidget,
    QFrame, QGroupBox, QProgressBar, QSlider,
)

from weightmaker import _consent
from weightmaker.annotate.labels import Annotation, load_labels, save_labels
from weightmaker.annotate.project import (
    COCO_KEYPOINTS, TASKS, KeypointSchema, Project, guess_flip_idx, remove_class_from_labels,
)
from weightmaker.gui import theme
from weightmaker.gui.canvas import Canvas, class_color
from weightmaker.gui.icons import icon
from weightmaker.gui.worker import Worker

DONE_MARK, EMPTY_MARK, TODO_MARK = "✔", "∅", "·"


def _section(text: str) -> QLabel:
    lbl = QLabel(text)
    theme.set_role(lbl, "section")
    return lbl


class KeypointDialog(QDialog):
    """Edit the keypoint names, flip pairs and skeleton for pose projects."""

    def __init__(self, schema: KeypointSchema, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Pose keypoints")
        self.resize(460, 520)
        self.names = QPlainTextEdit("\n".join(schema.names))
        self.skeleton = QPlainTextEdit("\n".join(f"{a} {b}" for a, b in schema.skeleton))
        preset = QPushButton("Use COCO 17 body keypoints")
        preset.clicked.connect(self._coco)
        form = QFormLayout()
        form.addRow(QLabel("One keypoint name per line, in order. Names with left/right are\n"
                           "paired automatically for horizontal-flip augmentation."))
        form.addRow("Keypoints", self.names)
        form.addRow("Skeleton lines\n(index pairs, 0-based)", self.skeleton)
        form.addRow(preset)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(bb)

    def _coco(self) -> None:
        self.names.setPlainText("\n".join(COCO_KEYPOINTS.names))
        self.skeleton.setPlainText("\n".join(f"{a} {b}" for a, b in COCO_KEYPOINTS.skeleton))

    def schema(self) -> KeypointSchema:
        names = [n.strip() for n in self.names.toPlainText().splitlines() if n.strip()]
        sk = []
        for line in self.skeleton.toPlainText().splitlines():
            parts = line.replace(",", " ").split()
            if len(parts) == 2 and all(p.isdigit() for p in parts):
                a, b = int(parts[0]), int(parts[1])
                if a < len(names) and b < len(names):
                    sk.append([a, b])
        return KeypointSchema(names=names, flip_idx=guess_flip_idx(names), skeleton=sk)


class AutoLabelDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        from weightmaker.annotate.assist import AUTO_LABEL_MODELS

        self.setWindowTitle("Auto-label with a model")
        self.models = AUTO_LABEL_MODELS
        self.model = QComboBox()
        for label, file, _ in self.models:
            self.model.addItem(f"{label}  [{file}]", file)
        self.model.addItem("Your own trained model (.pt)…", "custom")
        self.custom_path = ""
        self.model.currentIndexChanged.connect(self._maybe_browse)
        self.conf = QDoubleSpinBox()
        self.conf.setRange(0.01, 0.99)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(0.30)
        self.match = QRadioButton("Keep only predictions whose name matches one of my classes")
        self.add_new = QRadioButton("Keep everything, adding new classes for unknown names")
        self.to_current = QRadioButton("Keep everything as the currently selected class")
        self.match.setChecked(True)
        self.scope_current = QRadioButton("This frame")
        self.scope_unlabeled = QRadioButton("All frames that have no labels yet")
        self.scope_current.setChecked(True)
        form = QFormLayout()
        form.addRow("Model", self.model)
        form.addRow("Min confidence", self.conf)
        g1 = QGroupBox("Class names")
        v1 = QVBoxLayout(g1)
        for w in (self.match, self.add_new, self.to_current):
            v1.addWidget(w)
        g2 = QGroupBox("Frames")
        v2 = QVBoxLayout(g2)
        v2.addWidget(self.scope_current)
        v2.addWidget(self.scope_unlabeled)
        note = QLabel("Open-vocabulary YOLOE models look for your own class names, so give classes clear\n"
                      "English names (for example \"red car\", \"person\"). Always review the results.")
        note.setWordWrap(True)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(g1)
        lay.addWidget(g2)
        lay.addWidget(note)
        lay.addWidget(bb)

    def _maybe_browse(self) -> None:
        if self.model.currentData() == "custom":
            path, _ = QFileDialog.getOpenFileName(self, "Choose a YOLO .pt model", "", "PyTorch model (*.pt)")
            if path:
                self.custom_path = path
                self.model.setItemText(self.model.currentIndex(), f"Your own model: {Path(path).name}")
            else:
                self.model.setCurrentIndex(0)

    def weights(self) -> tuple[str, bool]:
        data = self.model.currentData()
        if data == "custom":
            return self.custom_path, False
        uses_prompts = next(p for _, f, p in self.models if f == data)
        return data, uses_prompts


class AnnotateTab(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.project: Project | None = None
        self.images: list[Path] = []
        self.index = -1
        self._dirty = False
        self._labeler = None
        self._sam_ready = False
        self._worker: Worker | None = None
        self._row_to_index: list[int] = []
        self._label_sizes: dict[str, int] = {}  # label file sizes by image stem, from one folder scan

        self.canvas = Canvas(self)
        self.canvas.changed.connect(self._on_changed)
        self.canvas.selection_changed.connect(self._on_selection)
        self.canvas.status.connect(lambda s: self.status.setText(s))
        self.canvas.sam_request.connect(self._run_sam)

        # ---- toolbar
        tb = QToolBar()
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        tb.setIconSize(QSize(17, 17))
        group = QActionGroup(self)
        self.tool_actions = {}
        for tool, text, key, ico in (("select", "Select", "V", "cursor"), ("box", "Box", "B", "square"),
                                     ("poly", "Polygon", "P", "polygon"), ("pose", "Pose", "K", "pose"),
                                     ("sam", "Smart segment", "S", "wand")):
            act = QAction(icon(ico), text, self, checkable=True)
            act.setToolTip(f"{text}  ({key})")
            act.setShortcut(QKeySequence(key))
            act.setShortcutContext(Qt.WidgetWithChildrenShortcut)
            act.triggered.connect(lambda _=False, t=tool: self.set_tool(t))
            group.addAction(act)
            tb.addAction(act)
            self.addAction(act)
            self.tool_actions[tool] = act
        tb.addSeparator()
        for text, tip, key, slot, ico, icon_only in (
                ("Previous", "Previous frame  (A)", "A", self.prev_image, "chevron-left", True),
                ("Next", "Next frame  (D)", "D", self.next_image, "chevron-right", True),
                (None, None, None, None, None, None),
                ("Copy previous", "Copy labels from the previous frame  (C)", "C", self.copy_previous, "copy", False),
                ("Mark empty", "Mark this frame as having no objects  (E)", "E", self.mark_empty, "empty", False),
                (None, None, None, None, None, None),
                ("Undo", "Undo  (Ctrl+Z)", QKeySequence.Undo, self.canvas.undo, "undo", True),
                ("Redo", "Redo  (Ctrl+Y)", QKeySequence.Redo, self.canvas.redo, "redo", True),
                (None, None, None, None, None, None),
                ("Auto-label…", "Label frames with a detection or segmentation model  (Ctrl+L)", "Ctrl+L",
                 self.auto_label, "sparkles", False)):
            if text is None:
                tb.addSeparator()
                continue
            act = QAction(icon(ico), text, self)
            act.setToolTip(tip)
            act.setShortcut(QKeySequence(key))
            act.setShortcutContext(Qt.WidgetWithChildrenShortcut)
            act.triggered.connect(slot)
            tb.addAction(act)
            self.addAction(act)
            if icon_only:
                tb.widgetForAction(act).setToolButtonStyle(Qt.ToolButtonIconOnly)
        strip = QFrame()
        strip.setObjectName("ToolStrip")
        sl = QHBoxLayout(strip)
        sl.setContentsMargins(6, 4, 6, 4)
        sl.addWidget(tb)
        sl.addStretch(1)
        for i in range(9):
            sc = QShortcut(QKeySequence(str(i + 1)), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(lambda i=i: self._pick_class(i))

        # ---- left: frames
        self.frame_list = QListWidget()
        self.frame_list.currentRowChanged.connect(self._on_row)
        self.only_todo = QCheckBox("Show only frames without labels")
        self.only_todo.toggled.connect(self._refresh_list)
        self.progress_label = QLabel()
        theme.set_role(self.progress_label, "hint")
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(6)
        lv.addWidget(_section("FRAMES"))
        lv.addWidget(self.progress_bar)
        lv.addWidget(self.progress_label)
        lv.addWidget(self.only_todo)
        lv.addWidget(self.frame_list, 1)

        # ---- right: task, classes, instances
        self.task_combo = QComboBox()
        self.task_combo.addItems(["detect (boxes)", "segment (polygons)", "pose (keypoints)"])
        self.task_combo.currentIndexChanged.connect(self._on_task)
        self.kpt_btn = QPushButton("Edit keypoints…")
        self.kpt_btn.clicked.connect(self.edit_keypoints)
        self.class_list = QListWidget()
        self.class_list.currentRowChanged.connect(self._on_class_row)
        self.class_list.itemDoubleClicked.connect(lambda _: self.rename_class())
        self.kpt_btn.setIcon(icon("pose"))
        add_cls = QPushButton("Add")
        add_cls.setIcon(icon("plus"))
        add_cls.clicked.connect(self.add_class)
        ren_cls = QPushButton("Rename")
        ren_cls.setIcon(icon("pencil"))
        ren_cls.clicked.connect(self.rename_class)
        del_cls = QPushButton("Delete")
        del_cls.setIcon(icon("trash", "danger"))
        theme.set_role(del_cls, "destructive")
        del_cls.clicked.connect(self.delete_class)
        set_cls = QPushButton("Apply class to selected shape")
        set_cls.setIcon(icon("tag"))
        set_cls.clicked.connect(lambda: self.canvas.set_selected_class(max(0, self.class_list.currentRow())))
        self.ann_list = QListWidget()
        self.ann_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.ann_list.currentRowChanged.connect(lambda r: self.canvas.select(r) if r != self.canvas.selected else None)
        self.show_labels = QCheckBox("Show class names")
        self.show_labels.setChecked(True)
        self.show_labels.toggled.connect(self._toggle_labels)
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(0, 200)
        self.opacity.setValue(60)
        self.opacity.valueChanged.connect(self._set_opacity)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(6)
        rv.addWidget(_section("TASK"))
        rv.addWidget(self.task_combo)
        rv.addWidget(self.kpt_btn)
        rv.addSpacing(6)
        rv.addWidget(_section("CLASSES  ·  KEYS 1–9"))
        rv.addWidget(self.class_list, 2)
        row = QHBoxLayout()
        row.setSpacing(6)
        for b in (add_cls, ren_cls, del_cls):
            row.addWidget(b)
        rv.addLayout(row)
        rv.addWidget(set_cls)
        rv.addSpacing(6)
        rv.addWidget(_section("SHAPES ON THIS FRAME"))
        rv.addWidget(self.ann_list, 2)
        rv.addWidget(self.show_labels)
        op = QLabel("Fill opacity")
        theme.set_role(op, "hint")
        rv.addWidget(op)
        rv.addWidget(self.opacity)

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(self.canvas)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([230, 900, 270])
        self.canvas.setMinimumWidth(400)

        self.status = QLabel("Open or create a project to start annotating.")
        theme.set_role(self.status, "status")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        lay.addWidget(strip)
        lay.addWidget(split, 1)
        lay.addWidget(self.status)

        self._save_timer = QTimer(self, singleShot=True, interval=400)
        self._save_timer.timeout.connect(self.save_current)
        self.set_tool("box")
        self.setEnabled(False)

    # ------------------------------------------------------------- project
    def open_project(self, project: Project) -> None:
        self.save_current()
        self.project = project
        self.setEnabled(True)
        self.task_combo.blockSignals(True)
        self.task_combo.setCurrentIndex(TASKS.index(project.task))
        self.task_combo.blockSignals(False)
        self._apply_project_settings()
        self._refresh_classes()
        keep = self.images[self.index].name if 0 <= self.index < len(self.images) else None
        self.images = project.images()
        names = [i.name for i in self.images]
        self.index = names.index(keep) if keep in names else (0 if self.images else -1)
        self._refresh_list()
        if self.images:
            self.load_index(self.index)
        else:
            self.canvas.set_image(None, [])
            self.status.setText("This project has no frames yet. Use Import Video to extract some.")

    def reload_frames(self) -> None:
        if self.project:
            self.open_project(self.project)

    def _apply_project_settings(self) -> None:
        p = self.project
        self.canvas.task = p.task
        self.canvas.class_names = p.classes
        self.canvas.kpt_names = p.keypoints.names if p.task == "pose" else []
        self.canvas.skeleton = p.keypoints.skeleton
        self.kpt_btn.setVisible(p.task == "pose")
        self.tool_actions["pose"].setEnabled(p.task == "pose")
        self.canvas.update()

    def _num_kpts(self) -> int:
        return len(self.project.keypoints.names) if self.project and self.project.task == "pose" else 0

    # ------------------------------------------------------------- frames
    def _status_mark(self, img: Path) -> str:
        size = self._label_sizes.get(img.stem)
        if size is None:
            return TODO_MARK
        return DONE_MARK if size > 0 else EMPTY_MARK

    def _refresh_list(self) -> None:
        if not self.project:
            return
        current = self.images[self.index] if 0 <= self.index < len(self.images) else None
        self._label_sizes = self.project.label_sizes()
        self.frame_list.blockSignals(True)
        self.frame_list.clear()
        done = 0
        self._row_to_index = []
        for i, img in enumerate(self.images):
            mark = self._status_mark(img)
            done += mark != TODO_MARK
            if self.only_todo.isChecked() and mark != TODO_MARK and img != current:
                continue
            item = QListWidgetItem(f"{mark}  {img.name}")
            self.frame_list.addItem(item)
            self._row_to_index.append(i)
            if img == current:
                self.frame_list.setCurrentItem(item)
        self.frame_list.blockSignals(False)
        self._set_progress(done)

    def _set_progress(self, done: int) -> None:
        total = len(self.images)
        self.progress_label.setText(f"{done} of {total} frames labeled")
        self.progress_bar.setRange(0, max(total, 1))
        self.progress_bar.setValue(done)

    def _update_row_mark(self) -> None:
        if not (0 <= self.index < len(self.images)):
            return
        row = self._row_to_index.index(self.index) if self.index in self._row_to_index else -1
        img = self.images[self.index]
        lbl = self.project.label_path(img)
        if lbl.exists():
            self._label_sizes[img.stem] = lbl.stat().st_size
        else:
            self._label_sizes.pop(img.stem, None)
        if row >= 0:
            self.frame_list.item(row).setText(f"{self._status_mark(img)}  {img.name}")
        done = sum(1 for i in self.images if i.stem in self._label_sizes)
        self._set_progress(done)

    def _on_row(self, row: int) -> None:
        if row < 0 or row >= len(self._row_to_index):
            return
        self.load_index(self._row_to_index[row])

    def load_index(self, i: int) -> None:
        self.save_current()
        if not (0 <= i < len(self.images)):
            return
        self.index = i
        img_path = self.images[i]
        image = QImage(str(img_path))
        if image.isNull():
            # Clear the canvas: leaving the previous frame's shapes on screen
            # would let an edit (or "No objects") save them into this frame's
            # label file, which belongs to a different picture.
            self.canvas.set_image(None, [])
            self._dirty = False
            self._refresh_ann_list()
            self.status.setText(f"Could not read {img_path.name}. The file may be damaged or still being "
                                "written. Skip it, or delete it from the project folder.")
            return
        anns = load_labels(self.project.label_path(img_path), self.project.task, image.width(), image.height(),
                           self._num_kpts())
        self.canvas.set_image(image, anns)
        self._dirty = False
        self._refresh_ann_list()
        self.status.setText(f"{img_path.name}  {image.width()}×{image.height()}  ({i + 1}/{len(self.images)})")

    def next_image(self) -> None:
        row = self.frame_list.currentRow()
        if row + 1 < self.frame_list.count():
            self.frame_list.setCurrentRow(row + 1)

    def prev_image(self) -> None:
        row = self.frame_list.currentRow()
        if row > 0:
            self.frame_list.setCurrentRow(row - 1)

    # --------------------------------------------------------------- saving
    def _on_changed(self) -> None:
        self._dirty = True
        self._refresh_ann_list()
        self._save_timer.start()

    def save_current(self) -> None:
        if not (self._dirty and self.project and 0 <= self.index < len(self.images)):
            return
        if not self._has_image():  # the frame could not be read: nothing on screen belongs to it
            self._dirty = False
            return
        save_labels(self.project.label_path(self.images[self.index]), self.canvas.anns, self.project.task,
                    self.canvas.img_w, self.canvas.img_h, self._num_kpts())
        self._dirty = False
        self._update_row_mark()

    def mark_empty(self) -> None:
        """Record that this frame has no objects (a useful background example)."""
        if not self.project or self.index < 0:
            return
        if not self._has_image():
            self.next_image()
            return
        if self.canvas.anns:
            self.canvas.replace_annotations([])
        self._dirty = True
        self.save_current()
        self.next_image()

    def copy_previous(self) -> None:
        if not self.project or self.index <= 0 or not self._has_image():
            return
        prev = self.images[self.index - 1]
        img = QImageReader(str(prev)).size()
        if not img.isValid():
            self.status.setText(f"Could not read {prev.name}, so its labels can't be copied")
            return
        anns = load_labels(self.project.label_path(prev), self.project.task, img.width(), img.height(),
                           self._num_kpts())
        if not anns:
            self.status.setText("The previous frame has no labels to copy")
            return
        sx, sy = self.canvas.img_w / max(1, img.width()), self.canvas.img_h / max(1, img.height())
        for a in anns:
            a.box = [a.box[0] * sx, a.box[1] * sy, a.box[2] * sx, a.box[3] * sy] if a.box else a.box
            a.poly = [(x * sx, y * sy) for x, y in a.poly]
            a.kpts = [(x * sx, y * sy, v) for x, y, v in a.kpts]
        self.canvas.add_annotations(anns)
        self.status.setText(f"Copied {len(anns)} shapes from {prev.name}. Adjust them to match this frame.")

    # -------------------------------------------------------------- classes
    def _refresh_classes(self) -> None:
        cur = max(0, self.class_list.currentRow())
        self.class_list.blockSignals(True)
        self.class_list.clear()
        for i, name in enumerate(self.project.classes):
            item = QListWidgetItem(f"{i + 1}. {name}" if i < 9 else name)
            item.setForeground(class_color(i))
            self.class_list.addItem(item)
        self.class_list.blockSignals(False)
        self.class_list.setCurrentRow(min(cur, len(self.project.classes) - 1))
        self.canvas.class_names = self.project.classes

    def _on_class_row(self, row: int) -> None:
        if row >= 0:
            self.canvas.current_class = row
            self.canvas.update()

    def _pick_class(self, i: int) -> None:
        if self.project and i < len(self.project.classes):
            self.class_list.setCurrentRow(i)
            self.canvas.set_selected_class(i)

    def add_class(self) -> None:
        name, ok = QInputDialog.getText(self, "Add class", "Class name:")
        if ok and name.strip():
            self.project.classes.append(name.strip())
            self.project.save()
            self._refresh_classes()
            self.class_list.setCurrentRow(len(self.project.classes) - 1)

    def rename_class(self) -> None:
        row = self.class_list.currentRow()
        if row < 0:
            return
        name, ok = QInputDialog.getText(self, "Rename class", "New name:", text=self.project.classes[row])
        if ok and name.strip():
            self.project.classes[row] = name.strip()
            self.project.save()
            self._refresh_classes()

    def delete_class(self) -> None:
        row = self.class_list.currentRow()
        if row < 0 or len(self.project.classes) <= 1:
            return
        name = self.project.classes[row]
        if QMessageBox.question(self, "Delete class",
                                f"Delete class '{name}' and every label of it in all frames?") != QMessageBox.Yes:
            return
        self.save_current()
        n = remove_class_from_labels(self.project.labels_dir, row)
        del self.project.classes[row]
        self.project.save()
        self._refresh_classes()
        self.load_index(self.index)
        self.status.setText(f"Deleted class '{name}' ({n} labels removed)")

    # ----------------------------------------------------------- task/pose
    def _on_task(self, idx: int) -> None:
        if not self.project:
            return
        new = TASKS[idx]
        if new == self.project.task:
            return
        has_labels = any(self.project.labels_dir.glob("*.txt"))
        if has_labels and QMessageBox.question(
                self, "Change task",
                f"Switch this project from {self.project.task} to {new}?\n\n"
                "Existing labels are converted where possible: polygons become boxes for detect, "
                "boxes become rectangles for segment, and pose keeps boxes with empty keypoints.") != QMessageBox.Yes:
            self.task_combo.blockSignals(True)
            self.task_combo.setCurrentIndex(TASKS.index(self.project.task))
            self.task_combo.blockSignals(False)
            return
        self.save_current()
        self._convert_labels(self.project.task, new)
        self.project.task = new
        if new == "pose" and not self.project.keypoints.names:
            self.project.keypoints = copy.deepcopy(COCO_KEYPOINTS)
        self.project.save()
        self._apply_project_settings()
        self.load_index(self.index)

    def _convert_labels(self, old: str, new: str) -> None:
        k_old = len(self.project.keypoints.names) if old == "pose" else 0
        k_new = len(self.project.keypoints.names) if new == "pose" else 0
        for img in self.images:
            lbl = self.project.label_path(img)
            if not lbl.exists() or lbl.stat().st_size == 0:
                continue
            q = QImageReader(str(img)).size()  # reads the header only, no full decode
            anns = load_labels(lbl, old, q.width(), q.height(), k_old)
            if new == "pose":
                for a in anns:
                    if a.kind != "pose":
                        a.box, a.kind = list(a.bbox()), "pose"
            save_labels(lbl, anns, new, q.width(), q.height(), k_new)

    def edit_keypoints(self) -> None:
        dlg = KeypointDialog(self.project.keypoints, self)
        if dlg.exec() != QDialog.Accepted:
            return
        schema = dlg.schema()
        if not schema.names:
            QMessageBox.warning(self, "Keypoints", "Add at least one keypoint name.")
            return
        if len(schema.names) != len(self.project.keypoints.names) and any(self.project.labels_dir.glob("*.txt")):
            if QMessageBox.question(self, "Keypoints",
                                    "The number of keypoints changed. Existing pose labels will be padded or "
                                    "trimmed to match. Continue?") != QMessageBox.Yes:
                return
            self.save_current()
            old_k = len(self.project.keypoints.names)
            for img in self.images:
                lbl = self.project.label_path(img)
                if lbl.exists() and lbl.stat().st_size:
                    q = QImageReader(str(img)).size()
                    anns = load_labels(lbl, "pose", q.width(), q.height(), old_k)
                    save_labels(lbl, anns, "pose", q.width(), q.height(), len(schema.names))
        self.project.keypoints = schema
        self.project.save()
        self._apply_project_settings()
        self.load_index(self.index)

    # ------------------------------------------------------------ shapes UI
    def set_tool(self, tool: str) -> None:
        self.canvas.set_tool(tool)
        self.tool_actions[tool].setChecked(True)
        if tool == "sam" and not self._prepare_sam():
            self.set_tool("poly")

    def _refresh_ann_list(self) -> None:
        self.ann_list.blockSignals(True)
        self.ann_list.clear()
        names = self.project.classes if self.project else []
        for a in self.canvas.anns:
            name = names[a.cls] if a.cls < len(names) else f"class {a.cls}"
            extra = f", {sum(1 for k in a.kpts if k[2] > 0)}/{len(self.canvas.kpt_names)} keypoints" \
                if a.kind == "pose" else (f", {len(a.poly)} points" if a.kind == "poly" else "")
            item = QListWidgetItem(f"{name} ({a.kind}{extra})")
            item.setForeground(class_color(a.cls))
            self.ann_list.addItem(item)
        self.ann_list.setCurrentRow(self.canvas.selected)
        self.ann_list.blockSignals(False)

    def _on_selection(self, i: int) -> None:
        self.ann_list.blockSignals(True)
        self.ann_list.setCurrentRow(i)
        self.ann_list.blockSignals(False)
        if 0 <= i < len(self.canvas.anns):
            self.class_list.blockSignals(True)
            self.class_list.setCurrentRow(self.canvas.anns[i].cls)
            self.class_list.blockSignals(False)

    def _toggle_labels(self, on: bool) -> None:
        self.canvas.show_labels = on
        self.canvas.update()

    def _set_opacity(self, v: int) -> None:
        self.canvas.fill_alpha = v
        self.canvas.update()

    # ---------------------------------------------------- model assistance
    def _ensure_ultralytics(self) -> bool:
        if not _consent.ensure_torch(self):
            return False
        if not _consent.ensure_packages(["ultralytics"], self, "Runs the labeling models (YOLO, YOLOE, SAM)."):
            return False
        if self._labeler is None:
            from weightmaker.annotate.assist import Labeler

            self._labeler = Labeler()
        return True

    def _prepare_sam(self) -> bool:
        if self._sam_ready:
            return True
        if not self._ensure_ultralytics():
            return False
        from weightmaker.annotate.assist import SAM_MODEL, ensure_model

        path = ensure_model(SAM_MODEL, self)
        self._sam_ready = path is not None
        return self._sam_ready

    def _has_image(self) -> bool:
        """True when the canvas shows the current frame (False after a read error)."""
        return self.canvas.pixmap is not None and self.canvas.img_w > 0

    def _current_bgr(self):
        from weightmaker.video.extract import imread_unicode

        return imread_unicode(self.images[self.index])

    def _run_sam(self, points: list, labels: list, box) -> None:
        if not self._sam_ready or self.index < 0 or not self._has_image():
            return
        bgr = self._current_bgr()
        if bgr is None:
            self.status.setText(f"Could not read {self.images[self.index].name}")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            poly = self._labeler.segment_prompt(bgr, points, labels, box)
        except Exception as exc:
            QMessageBox.warning(self, "Smart segment", f"Segmentation failed:\n{exc}")
            poly = []
        finally:
            QApplication.restoreOverrideCursor()
        self.canvas.set_sam_preview(poly)
        self.status.setText("Press Enter to keep this shape, add more clicks to refine, Esc to start over"
                            if poly else "No object found there. Try another click or drag a box.")

    def auto_label(self) -> None:
        if not self.project or self.index < 0:
            return
        dlg = AutoLabelDialog(self)
        if dlg.exec() != QDialog.Accepted:
            return
        weights, uses_prompts = dlg.weights()
        if not weights or not self._ensure_ultralytics():
            return
        from weightmaker.annotate.assist import CLIP_SPEC, ensure_model

        if uses_prompts and not _consent.ensure_packages(
                [CLIP_SPEC], self, "Open-vocabulary YOLOE models need the CLIP text encoder to read class names."):
            return
        path = ensure_model(weights, self)
        if path is None:
            return
        mode = "match" if dlg.match.isChecked() else ("add" if dlg.add_new.isChecked() else "current")
        prompts = list(self.project.classes) if uses_prompts else None
        conf = dlg.conf.value()
        self.save_current()

        if dlg.scope_current.isChecked():
            bgr = self._current_bgr() if self._has_image() else None
            if bgr is None:
                self.status.setText(f"Could not read {self.images[self.index].name}")
                return
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                preds = self._labeler.predict(path, bgr, conf, prompts)
            except Exception as exc:
                QApplication.restoreOverrideCursor()
                QMessageBox.warning(self, "Auto-label", f"The model failed:\n{exc}")
                return
            QApplication.restoreOverrideCursor()
            anns = self._map_predictions(preds, mode)
            self.canvas.add_annotations(anns)
            self.status.setText(f"Added {len(anns)} predicted shapes. Review and fix them, then move on.")
            return

        todo = [img for img in self.images if not self.project.label_path(img).exists()]
        if not todo:
            QMessageBox.information(self, "Auto-label", "Every frame already has labels.")
            return
        dlg_p = QProgressDialog("Auto-labeling…", "Cancel", 0, 1000, self)
        dlg_p.setWindowModality(Qt.WindowModal)
        dlg_p.setMinimumDuration(0)

        def job(progress, is_cancelled):
            from weightmaker.video.extract import imread_unicode

            count = 0
            for n, img in enumerate(todo):
                if is_cancelled():
                    break
                bgr = imread_unicode(img)
                if bgr is None:
                    continue
                preds = self._labeler.predict(path, bgr, conf, prompts)
                anns = self._map_predictions(preds, mode, save=False)
                h, w = bgr.shape[:2]
                if anns:
                    save_labels(self.project.label_path(img), anns, self.project.task, w, h, self._num_kpts())
                    count += 1
                progress((n + 1) / len(todo), f"{n + 1}/{len(todo)} frames, {count} with detections")
            return count

        self._worker = Worker(job)
        self._worker.progress.connect(lambda f, m: (dlg_p.setValue(int(f * 1000)), dlg_p.setLabelText(m)))
        dlg_p.canceled.connect(self._worker.cancel)

        def finished(result):
            dlg_p.close()
            self.project.save()
            self._refresh_classes()
            self._refresh_list()
            self.load_index(self.index)
            QMessageBox.information(self, "Auto-label",
                                    f"Pre-labeled {result} frames. Frames with no detections were left unlabeled.\n"
                                    "Check every frame before training; model mistakes become training mistakes.")

        def failed(msg):
            dlg_p.close()
            QMessageBox.warning(self, "Auto-label", msg)

        self._worker.done.connect(finished)
        self._worker.failed.connect(failed)
        self._worker.start()

    def _map_predictions(self, preds, mode: str, save: bool = True) -> list[Annotation]:
        out = []
        lookup = {c.lower(): i for i, c in enumerate(self.project.classes)}
        for p in preds:
            key = p.name.lower()
            if mode == "current":
                cls = self.canvas.current_class
            elif key in lookup:
                cls = lookup[key]
            elif mode == "add":
                self.project.classes.append(p.name)
                lookup[key] = cls = len(self.project.classes) - 1
            else:
                continue
            a = p.ann
            a.cls = cls
            task = self.project.task
            if task == "pose" and a.kind != "pose":
                a = Annotation(cls, "pose", box=list(a.bbox()))
            elif task != "pose" and a.kind == "pose":
                a = Annotation(cls, "box", box=list(a.bbox()))
            if task == "pose":
                k = self._num_kpts()
                a.kpts = (a.kpts + [(0.0, 0.0, 0)] * k)[:k]
            out.append(a)
        if save and mode == "add":
            self.project.save()
            self._refresh_classes()
        return out
