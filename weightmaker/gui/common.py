"""Small shared widgets for the Augment and Train tabs."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton, QWidget


class DatasetPicker(QWidget):
    """Line edit + Browse for a dataset folder or data.yaml."""

    changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText("Dataset folder (contains data.yaml) or the data.yaml file")
        self.edit.editingFinished.connect(lambda: self.changed.emit(self.path()))
        from weightmaker.gui import theme
        from weightmaker.gui.icons import icon

        lay.setSpacing(8)
        b1 = QPushButton("Folder…")
        b1.setIcon(icon("folder"))
        b1.clicked.connect(self._pick_dir)
        b2 = QPushButton("data.yaml…")
        b2.setIcon(icon("file"))
        b2.clicked.connect(self._pick_yaml)
        cap = QLabel("Dataset")
        theme.set_role(cap, "hint")
        lay.addWidget(cap)
        lay.addWidget(self.edit, 1)
        lay.addWidget(b1)
        lay.addWidget(b2)

    def path(self) -> str:
        return self.edit.text().strip().strip('"')

    def set_path(self, p: str) -> None:
        self.edit.setText(str(p))
        self.changed.emit(self.path())

    def _pick_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Choose dataset folder", self.path() or str(Path.home()))
        if d:
            self.set_path(d)

    def _pick_yaml(self):
        f, _ = QFileDialog.getOpenFileName(self, "Choose data.yaml", self.path() or str(Path.home()), "YAML (*.yaml *.yml)")
        if f:
            self.set_path(f)


def to_pixmap(img_bgr: np.ndarray, max_w: int = 480, max_h: int = 360) -> QPixmap:
    h, w = img_bgr.shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    if s < 1:
        img_bgr = cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class ImageView(QLabel):
    def __init__(self, caption: str, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 240)
        self.setObjectName("ImageView")
        self.setText(caption)
