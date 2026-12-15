"""Augment tab: pick effects, preview them, write augmented copies."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox,
    QProgressBar, QPushButton, QScrollArea, QSlider, QSpinBox, QVBoxLayout, QWidget,
)

from ..augment.labels import DatasetInfo, label_path_for, read_labels
from ..augment.ops import OPS, ORDER, OpContext
from ..augment.pipeline import (
    AUG_PREFIX, AugmentConfig, OpSetting, _imread, aug_root, aug_yaml, augment_dataset, augment_one,
    base_dataset, draw_instances, load_settings, remove_augmented, stale_reason,
)
from . import theme
from .common import DatasetPicker, ImageView, to_pixmap
from .icons import icon


class _Worker(QObject):
    progress = Signal(int, int, str)
    finished = Signal(int, str)

    def __init__(self, info: DatasetInfo, cfg: AugmentConfig):
        super().__init__()
        self.info, self.cfg, self.cancel = info, cfg, False

    def run(self):
        try:
            n = augment_dataset(self.info, self.cfg, self._progress)
            self.finished.emit(n, "")
        except Exception as exc:  # noqa: BLE001
            self.finished.emit(0, str(exc))

    def _progress(self, done, total, msg):
        self.progress.emit(done, total, msg)
        return not self.cancel


class AugmentTab(QWidget):
    #: emitted with the augmented data.yaml path after copies are created,
    #: or the original data.yaml after they are removed
    dataset_ready = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.info: DatasetInfo | None = None
        self.rows: dict[str, tuple[QCheckBox, QDoubleSpinBox, QSlider]] = {}
        self._thread: QThread | None = None
        self._rng = np.random.default_rng()
        self._preview_src = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)
        self.picker = DatasetPicker()
        self.picker.changed.connect(self.load)
        root.addWidget(self.picker)
        self.summary = QLabel("Choose a dataset made on the Dataset page.")
        self.summary.setWordWrap(True)
        theme.set_role(self.summary, "hint")
        root.addWidget(self.summary)

        body = QHBoxLayout()
        body.setSpacing(18)
        root.addLayout(body, 1)

        # --- effect list
        effects = QWidget()
        ev = QVBoxLayout(effects)
        ev.setContentsMargins(0, 0, 10, 0)
        groups: dict[str, QGridLayout] = {}
        for key in ORDER:
            label, group, _fn, default_strength = OPS[key]
            if group not in groups:
                box = QGroupBox(group)
                g = QGridLayout(box)
                g.setHorizontalSpacing(12)
                g.setVerticalSpacing(6)
                g.setColumnStretch(2, 1)
                g.setColumnMinimumWidth(0, 200)
                for col, text in ((1, "Chance"), (2, "Strength")):
                    h = QLabel(text)
                    theme.set_role(h, "hint")
                    g.addWidget(h, 0, col)
                groups[group] = g
                ev.addWidget(box)
            g = groups[group]
            r = g.rowCount()
            cb = QCheckBox(label)
            prob = QDoubleSpinBox()
            prob.setRange(0, 1)
            prob.setSingleStep(0.05)
            prob.setValue(0.5)
            prob.setFixedWidth(92)
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(0, 100)
            sl.setValue(int(default_strength * 100))
            g.addWidget(cb, r, 0)
            g.addWidget(prob, r, 1)
            g.addWidget(sl, r, 2)
            self.rows[key] = (cb, prob, sl)
            for w in (cb, prob, sl):
                (w.toggled if w is cb else w.valueChanged).connect(self._maybe_live_preview)
        opts = QGroupBox("Output")
        og = QGridLayout(opts)
        self.copies = QSpinBox()
        self.copies.setRange(1, 20)
        self.copies.setValue(2)
        self.max_ops = QSpinBox()
        self.max_ops.setRange(1, len(ORDER))
        self.max_ops.setValue(3)
        og.addWidget(QLabel("Copies per training image"), 0, 0)
        og.addWidget(self.copies, 0, 1)
        og.addWidget(QLabel("Max effects per copy"), 1, 0)
        og.addWidget(self.max_ops, 1, 1)
        note = QLabel("Copies are saved in a separate folder next to the dataset (<name>_aug) and "
                      "only added to training. Validation images stay real, so the scores measure "
                      "the model on unaltered frames.")
        note.setWordWrap(True)
        theme.set_role(note, "hint")
        og.addWidget(note, 2, 0, 1, 2)
        ev.addWidget(opts)
        ev.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(effects)
        scroll.setMinimumWidth(470)
        body.addWidget(scroll)

        # --- preview
        pv = QVBoxLayout()
        pv.setSpacing(6)
        self.view_src = ImageView("Original")
        self.view_aug = ImageView("Augmented")
        self.applied = QLabel("")
        self.applied.setWordWrap(True)
        theme.set_role(self.applied, "hint")
        for cap, view in (("ORIGINAL", self.view_src), ("AUGMENTED PREVIEW", self.view_aug)):
            h = QLabel(cap)
            theme.set_role(h, "section")
            pv.addWidget(h)
            pv.addWidget(view, 1)
        prow = QHBoxLayout()
        prow.addWidget(self.applied, 1)
        b = QPushButton("New preview")
        b.setIcon(icon("shuffle"))
        b.setToolTip("Pick another training image and roll new random effects")
        b.clicked.connect(self.preview)
        prow.addWidget(b)
        pv.addLayout(prow)
        body.addLayout(pv, 1)

        # --- actions
        act = QHBoxLayout()
        act.setSpacing(10)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.run_btn = QPushButton("Create augmented copies")
        theme.set_role(self.run_btn, "primary")
        self.run_btn.setIcon(icon("sparkles", "on_accent"))
        self.run_btn.clicked.connect(self.run)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel)
        self.remove_btn = QPushButton("Remove augmented copies")
        self.remove_btn.setIcon(icon("trash", "danger"))
        theme.set_role(self.remove_btn, "destructive")
        self.remove_btn.clicked.connect(self.remove)
        act.addWidget(self.progress, 1)
        act.addSpacing(12)
        act.addWidget(self.remove_btn)
        act.addWidget(self.cancel_btn)
        act.addWidget(self.run_btn)
        root.addLayout(act)
        self.set_config(AugmentConfig())

    # ----------------------------------------------------------- config

    def config(self) -> AugmentConfig:
        ops = {k: OpSetting(cb.isChecked(), prob.value(), sl.value() / 100) for k, (cb, prob, sl) in self.rows.items()}
        return AugmentConfig(copies_per_image=self.copies.value(), max_ops_per_copy=self.max_ops.value(), ops=ops)

    def set_config(self, cfg: AugmentConfig) -> None:
        for k, s in cfg.ops.items():
            cb, prob, sl = self.rows[k]
            cb.setChecked(s.enabled)
            prob.setValue(s.prob)
            sl.setValue(int(s.strength * 100))
        self.copies.setValue(cfg.copies_per_image)
        self.max_ops.setValue(cfg.max_ops_per_copy)

    # ----------------------------------------------------------- dataset

    def set_dataset(self, path: str) -> None:
        """Hook for other tabs to point this tab at a dataset."""
        self.picker.set_path(path)

    def load(self, path: str) -> None:
        if not path:
            return
        try:
            self.info = base_dataset(path)
        except Exception as exc:  # noqa: BLE001
            self.info = None
            self.summary.setText(f"Could not read dataset: {exc}")
            return
        saved = load_settings(self.info)
        if saved:
            self.set_config(saved)
        self._refresh_summary()
        self.preview()

    def _aug_count(self) -> int:
        d = aug_root(self.info) / "images" / "train"
        return len(list(d.glob(AUG_PREFIX + "*"))) if d.exists() else 0

    def _refresh_summary(self):
        i = self.info
        if not i:
            return
        try:
            self.info = i = base_dataset(i.yaml_path)
        except Exception:  # noqa: BLE001
            pass
        n_aug = self._aug_count()
        warn = ""
        if n_aug:
            stale = stale_reason(i)
            warn = f"\nAugmented copies: {n_aug} in {aug_root(i)}" + (f"\n⚠ {stale}" if stale else "")
        if i.task == "pose" and not i.flip_idx:
            warn += "\nMirroring is skipped: data.yaml has no flip_idx for the keypoints."
        self.summary.setText(
            f"Task: {i.task}   Classes: {len(i.names)}   Train images: {len(i.train_images)}   "
            f"Val images: {len(i.val_images)}{warn}")

    # ----------------------------------------------------------- preview

    def _maybe_live_preview(self, *_):
        if self._preview_src is not None:
            self._render_preview()

    def preview(self):
        if not self.info:
            return
        originals = self.info.train_images
        if not originals:
            return
        src = originals[self._rng.integers(len(originals))]
        img = _imread(src)
        if img is None:
            return
        h, w = img.shape[:2]
        inst = read_labels(label_path_for(src), w, h, self.info.task, self.info.kpt_shape)
        self._preview_src = (img, inst)
        self._seed = int(self._rng.integers(1 << 31))
        self.view_src.setPixmap(to_pixmap(draw_instances(img, inst, self.info.names)))
        self._render_preview()

    def _render_preview(self):
        img, inst = self._preview_src
        rng = np.random.default_rng(self._seed)
        ctx = OpContext(flip_idx=self.info.flip_idx, task=self.info.task)
        out, out_inst, used = augment_one(img.copy(), inst, self.config(), rng, ctx)
        self.view_aug.setPixmap(to_pixmap(draw_instances(out, out_inst, self.info.names)))
        self.applied.setText("Applied: " + (", ".join(OPS[k][0] for k in used) or "nothing (no effects ticked)"))

    # ----------------------------------------------------------- run

    def run(self):
        if not self.info:
            QMessageBox.warning(self, "No dataset", "Choose a dataset first.")
            return
        cfg = self.config()
        if not any(s.enabled for s in cfg.ops.values()):
            QMessageBox.warning(self, "No effects", "Tick at least one effect.")
            return
        n_orig = len(self.info.train_images)
        if self._aug_count():
            if QMessageBox.question(self, "Replace augmented copies?",
                                    "This dataset already has augmented copies. Replace them?") != QMessageBox.StandardButton.Yes:
                return
        self.run_btn.setEnabled(False)
        self.remove_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress.setRange(0, n_orig)
        self._thread = QThread(self)
        self._worker = _Worker(self.info, cfg)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(lambda d, t, m: self.progress.setValue(d))
        self._worker.finished.connect(self._done)
        self._thread.start()

    def _cancel(self):
        if self._thread:
            self._worker.cancel = True

    def _done(self, n: int, err: str):
        self._thread.quit()
        self._thread.wait()
        self._thread = None
        self.run_btn.setEnabled(True)
        self.remove_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self._refresh_summary()
        if err:
            QMessageBox.critical(self, "Augmentation failed", err)
        else:
            self.dataset_ready.emit(str(aug_yaml(self.info)))
            QMessageBox.information(self, "Done", f"Wrote {n} augmented images to {aug_root(self.info)}.\n"
                                    "The Train tab will include them.")

    def remove(self):
        if not self.info:
            return
        try:
            n = remove_augmented(self.info)
        except OSError as exc:  # a file is locked (training run, Explorer preview) or protected
            self._refresh_summary()
            QMessageBox.warning(self, "Could not remove augmented copies", str(exc))
            return
        self._refresh_summary()
        self.dataset_ready.emit(str(self.info.yaml_path))
        QMessageBox.information(self, "Removed", f"Removed {n} augmented images.")
