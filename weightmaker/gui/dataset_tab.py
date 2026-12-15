"""Dataset tab: split labeled frames into train/val and write data.yaml."""

from __future__ import annotations

import os
import subprocess
import sys

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QMessageBox,
    QPlainTextEdit,
    QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from weightmaker.annotate.dataset import BuildSettings, build_dataset
from weightmaker.annotate.project import Project
from weightmaker.gui import theme
from weightmaker.gui.icons import icon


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
        theme.set_role(self.summary, "hint")
        self.stats: dict[str, QLabel] = {}
        stats = QHBoxLayout()
        stats.setSpacing(12)
        for key, caption in (("frames", "Frames"), ("labeled", "Labeled"), ("empty", "Background"),
                             ("classes", "Classes")):
            tile = QFrame()
            theme.set_role(tile, "card")
            tl = QVBoxLayout(tile)
            tl.setContentsMargins(16, 12, 16, 12)
            tl.setSpacing(0)
            num = QLabel("–")
            num.setStyleSheet("font-size: 24px; font-weight: 600;")
            cap = QLabel(caption)
            theme.set_role(cap, "hint")
            tl.addWidget(num)
            tl.addWidget(cap)
            stats.addWidget(tile, 1)
            self.stats[key] = num
        self.val = QDoubleSpinBox()
        self.val.setRange(0.0, 0.5)
        self.val.setSingleStep(0.05)
        self.val.setValue(0.2)
        self.val.setToolTip("Share of frames held back to measure the model (0.2 = 20%).")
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
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(10)
        form.addRow("Validation share", self.val)
        form.addRow("Keep runs of frames together", self.block)
        form.addRow("Random seed", self.seed)
        form.addRow(self.background)
        box = QGroupBox("Split settings")
        box.setLayout(form)
        self.build_btn = QPushButton("Build dataset")
        theme.set_role(self.build_btn, "primary")
        self.build_btn.setIcon(icon("layers", "on_accent"))
        self.build_btn.clicked.connect(self.build)
        self.open_btn = QPushButton("Open dataset folder")
        self.open_btn.setIcon(icon("folder"))
        self.open_btn.clicked.connect(lambda: self.project and open_folder(self.project.dataset_dir))
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setPlaceholderText("Build the dataset to see the train/val split and how many examples "
                                       "each class has.")
        theme.set_role(self.report, "console")
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.open_btn)
        row.addWidget(self.build_btn)
        box.setMaximumWidth(760)
        rep = QLabel("REPORT")
        theme.set_role(rep, "section")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        lay.addLayout(stats)
        lay.addWidget(self.summary)
        lay.addWidget(box)
        lay.addLayout(row)
        lay.addSpacing(4)
        lay.addWidget(rep)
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
        label_sizes = self.project.label_sizes()  # one directory scan, not two stats per frame
        sizes = [label_sizes.get(i.stem, -1) for i in imgs]
        labeled = sum(sz >= 0 for sz in sizes)
        self.stats["frames"].setText(str(len(imgs)))
        self.stats["labeled"].setText(str(labeled))
        self.stats["empty"].setText(str(sum(sz == 0 for sz in sizes)))
        self.stats["classes"].setText(str(len(self.project.classes)))
        self.summary.setText(
            f"{self.project.name} · {self.project.task} · {labeled} of {len(imgs)} frames labeled · "
            f"Classes: {', '.join(self.project.classes)}"
            + (f" · Keypoints: {len(self.project.keypoints.names)}" if self.project.task == "pose" else ""))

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
                 f"Frames skipped because they are not labeled yet: {r.skipped_unlabeled}"]
        if r.clamped_lines:
            lines.append(f"Labels slightly outside the image, clamped to the edge: {r.clamped_lines}")
        if r.dropped_lines:
            lines.append(f"Broken labels left out (unknown class or wrong format): {r.dropped_lines}"
                         + (f"  in {', '.join(r.problem_files)}" if r.problem_files else ""))
        if r.duplicate_images:
            shown = ", ".join(r.duplicate_images[:10]) + (" ..." if len(r.duplicate_images) > 10 else "")
            lines.append(f"Images left out because another image has the same name with a different "
                         f"extension (they would share one label file): {len(r.duplicate_images)}  {shown}")
        lines += ["", "Instances per class:"]
        for i, name in enumerate(self.project.classes):
            n = r.instances.get(i, 0)
            lines.append(f"  {i}: {name:<24} {n}" + ("   ← no examples yet" if n == 0 else ""))
        self.report.setPlainText("\n".join(lines))
        self.dataset_built.emit(r.data_yaml)
