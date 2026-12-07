"""Dataset tab: split labeled frames into train/val and write data.yaml."""

from __future__ import annotations

import os
import subprocess
import sys

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit,
    QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from weightmaker.annotate.dataset import BuildSettings, build_dataset
from weightmaker.annotate.project import Project


def open_folder(path) -> None:
    if sys.platform == "win32":
        os.startfile(str(path))  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


class DatasetTab(QWidget):
    dataset_built = Signal(object)  # Path to data.yaml

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.project: Project | None = None
        self.summary = QLabel("No project open.")
        self.summary.setWordWrap(True)
        self.val = QDoubleSpinBox()
        self.val.setRange(0.0, 0.5)
        self.val.setSingleStep(0.05)
        self.val.setValue(0.2)
        self.block = QSpinBox()
        self.block.setRange(1, 1000)
        self.block.setValue(10)
        self.block.setToolTip("Consecutive frames stay together on one side of the split so near-identical "
                              "frames don't leak into validation.")
        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        self.background = QCheckBox("Include frames marked empty (background examples)")
        self.background.setChecked(True)
        form = QFormLayout()
        form.addRow("Validation share", self.val)
        form.addRow("Keep runs of frames together", self.block)
        form.addRow("Random seed", self.seed)
        form.addRow(self.background)
        box = QGroupBox("Split settings")
        box.setLayout(form)
        self.build_btn = QPushButton("Build dataset")
        self.build_btn.setMinimumHeight(36)
        self.build_btn.clicked.connect(self.build)
        self.open_btn = QPushButton("Open dataset folder")
        self.open_btn.clicked.connect(lambda: self.project and open_folder(self.project.dataset_dir))
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        row = QHBoxLayout()
        row.addWidget(self.build_btn, 1)
        row.addWidget(self.open_btn)
        lay = QVBoxLayout(self)
        lay.addWidget(self.summary)
        lay.addWidget(box)
        lay.addLayout(row)
        lay.addWidget(self.report, 1)
        self.setEnabled(False)

    def open_project(self, project: Project) -> None:
        self.project = project
        self.setEnabled(True)
        self.refresh()

    def refresh(self) -> None:
        if not self.project:
            return
        imgs = self.project.images()
        labeled = sum(self.project.label_path(i).exists() for i in imgs)
        self.summary.setText(
            f"<b>{self.project.name}</b> ({self.project.task}) — {labeled} of {len(imgs)} frames labeled. "
            f"Classes: {', '.join(self.project.classes)}"
            + (f". Keypoints: {len(self.project.keypoints.names)}" if self.project.task == "pose" else ""))

    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        self.refresh()

    def build(self) -> None:
        if not self.project:
            return
        s = BuildSettings(val_ratio=self.val.value(), block_size=self.block.value(), seed=self.seed.value(),
                          include_background=self.background.isChecked())
        try:
            r = build_dataset(self.project, s)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Build dataset", str(exc))
            return
        lines = [f"Dataset written to {self.project.dataset_dir}",
                 f"data.yaml: {r.data_yaml}",
                 f"Train images: {r.train}   Val images: {r.val}   Background (empty) images: {r.background}",
                 f"Frames skipped because they are not labeled yet: {r.skipped_unlabeled}",
                 "", "Instances per class:"]
        for i, name in enumerate(self.project.classes):
            n = r.instances.get(i, 0)
            lines.append(f"  {i}: {name:<24} {n}" + ("   ← no examples yet" if n == 0 else ""))
        self.report.setPlainText("\n".join(lines))
        self.dataset_built.emit(r.data_yaml)
