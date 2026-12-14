"""Train tab: choose base model, size and image size, train on the GPU, export ONNX."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QSpinBox, QVBoxLayout, QWidget,
)

from .. import deps
from ..augment.pipeline import aug_yaml, base_dataset, stale_reason
from ..train.config import ExportConfig, TrainConfig
from ..train.models import FAMILIES, IMAGE_SIZES, SIZES, suggested_batch, weight_name
from . import theme
from .common import DatasetPicker
from .icons import icon

PKG_PARENT = str(Path(__file__).resolve().parents[2])

OUTPUT_LAYOUTS = {
    "raw": "Raw, NMS done by the app using it (YOLOv8/YOLO11 layout, most widely supported)",
    "end2end": "NMS-free end-to-end (YOLO26 only; rows of x1 y1 x2 y2 score class)",
    "nms": "NMS built into the model",
}


def app_data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    d = Path(base) / "WeightMaker"
    d.mkdir(parents=True, exist_ok=True)
    return d


def weights_dir() -> Path:
    d = app_data_dir() / "weights"
    d.mkdir(parents=True, exist_ok=True)
    return d


class _Installer(QObject):
    log = Signal(str)
    finished = Signal(bool)

    def __init__(self, need_torch: bool, packages: list[str]):
        super().__init__()
        self.need_torch, self.packages = need_torch, packages

    def run(self):
        try:
            ok = deps.install(self.need_torch, self.packages, log=self.log.emit)
        except Exception as exc:  # noqa: BLE001
            self.log.emit(str(exc))
            ok = False
        self.finished.emit(ok)


class TrainTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.proc: QProcess | None = None
        self.last_save_dir: str = ""
        self.last_onnx: str = ""
        self._pending: TrainConfig | None = None
        self._out_buf = b""          # worker output not yet ended by a newline
        self._stopped = False        # True when the user pressed Stop
        self._last_error = ""        # message of the worker's last @@error event

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)
        self.picker = DatasetPicker()
        self.picker.changed.connect(self._dataset_changed)
        root.addWidget(self.picker)
        self.ds_label = QLabel("")
        self.ds_label.setWordWrap(True)
        theme.set_role(self.ds_label, "hint")
        root.addWidget(self.ds_label)
        self.use_aug = QCheckBox("Include augmented copies from the Augment tab")
        self.use_aug.setEnabled(False)
        root.addWidget(self.use_aug)

        top = QHBoxLayout()
        top.setSpacing(16)
        root.addLayout(top)

        # --- model
        mbox = QGroupBox("Model")
        mf = QFormLayout(mbox)
        self.task = QComboBox()
        self.task.addItems(["detect", "segment", "pose"])
        self.family = QComboBox()
        self.family.addItems(list(FAMILIES))
        self.size = QComboBox()
        for label, letter in SIZES.items():
            self.size.addItem(label, letter)
        self.size.setCurrentIndex(2)
        self.imgsz = QComboBox()
        for s in IMAGE_SIZES:
            self.imgsz.addItem(f"{s} x {s}", s)
        self.imgsz.setCurrentIndex(IMAGE_SIZES.index(640))
        self.pretrained = QCheckBox("Start from pretrained COCO weights (recommended)")
        self.pretrained.setChecked(True)
        self.base_label = QLabel()
        self.base_label.setWordWrap(True)
        theme.set_role(self.base_label, "hint")
        mf.addRow("Task", self.task)
        mf.addRow("YOLO base", self.family)
        mf.addRow("Model size", self.size)
        mf.addRow("Image size", self.imgsz)
        mf.addRow(self.pretrained)
        mf.addRow("Base file", self.base_label)
        for w in (self.task, self.family, self.size, self.imgsz):
            w.currentIndexChanged.connect(self._update_hints)
        self.pretrained.toggled.connect(self._update_hints)
        top.addWidget(mbox)

        # --- training
        tbox = QGroupBox("Training")
        tf = QFormLayout(tbox)
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 3000)
        self.epochs.setValue(100)
        self.patience = QSpinBox()
        self.patience.setRange(0, 1000)
        self.patience.setValue(30)
        self.batch_auto = QCheckBox("Auto (fit to GPU memory)")
        self.batch_auto.setChecked(True)
        self.batch = QSpinBox()
        self.batch.setRange(1, 512)
        self.batch.setEnabled(False)
        self.batch_auto.toggled.connect(lambda on: self.batch.setEnabled(not on))
        bl = QHBoxLayout()
        bl.addWidget(self.batch_auto)
        bl.addWidget(self.batch)
        self.device = QComboBox()
        self.device.addItem("NVIDIA GPU (CUDA)", "0")
        self.device.addItem("CPU (slow)", "cpu")
        self.workers = QSpinBox()
        self.workers.setRange(0, 32)
        self.workers.setValue(8)
        self.cache = QComboBox()
        self.cache.addItem("RAM (fastest, uses system memory)", "ram")
        self.cache.addItem("Disk", "disk")
        self.cache.addItem("Off", "")
        self.amp = QCheckBox("Mixed precision (AMP)")
        self.amp.setChecked(True)
        tf.addRow("Epochs", self.epochs)
        self.patience.setToolTip("Stop early when the validation score hasn't improved for this many epochs.")
        tf.addRow("Early-stop patience", self.patience)
        tf.addRow("Batch size", bl)
        tf.addRow("Device", self.device)
        tf.addRow("Data loader workers", self.workers)
        tf.addRow("Image cache", self.cache)
        tf.addRow(self.amp)
        top.addWidget(tbox)

        # --- on-the-fly augmentation
        abox = QGroupBox("On-the-fly augmentation (each epoch)")
        af = QGridLayout(abox)
        af.setHorizontalSpacing(12)
        af.setVerticalSpacing(10)
        af.setColumnStretch(1, 1)
        af.setColumnStretch(3, 1)
        self.hyp: dict[str, QDoubleSpinBox] = {}
        d = TrainConfig()
        for key, label, mx, step in [
            ("hsv_h", "Hue shift", 0.1, 0.005), ("hsv_s", "Saturation", 1, 0.05),
            ("hsv_v", "Brightness", 1, 0.05), ("degrees", "Rotation (deg)", 45, 1),
            ("translate", "Shift", 0.5, 0.05), ("scale", "Zoom", 0.9, 0.05),
            ("fliplr", "Mirror chance", 1, 0.05), ("mosaic", "Mosaic chance", 1, 0.05),
            ("mixup", "Mixup chance", 1, 0.05),
        ]:
            n = len(self.hyp)
            sp = QDoubleSpinBox()
            sp.setRange(0, mx)
            sp.setSingleStep(step)
            sp.setDecimals(3)
            sp.setValue(getattr(d, key))
            af.addWidget(QLabel(label), n // 2, (n % 2) * 2)
            af.addWidget(sp, n // 2, (n % 2) * 2 + 1)
            self.hyp[key] = sp

        # --- export
        ebox = QGroupBox("ONNX export")
        eg = QGridLayout(ebox)
        self.export_on = QCheckBox("Export ONNX when training finishes")
        self.export_on.setChecked(True)
        self.layout_combo = QComboBox()
        for k, v in OUTPUT_LAYOUTS.items():
            self.layout_combo.addItem(v, k)
        self.opset = QSpinBox()
        self.opset.setRange(11, 23)
        self.opset.setValue(ExportConfig().opset)
        self.simplify = QCheckBox("Simplify graph")
        self.simplify.setChecked(True)
        self.half = QCheckBox("FP16 weights (smaller, needs GPU)")
        self.dynamic = QCheckBox("Dynamic input size")
        self.layout_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.layout_combo.setMinimumContentsLength(20)
        self.layout_combo.setToolTip("\n".join(OUTPUT_LAYOUTS.values()))
        eg.setHorizontalSpacing(12)
        eg.setVerticalSpacing(10)
        eg.setColumnStretch(1, 1)
        eg.addWidget(self.export_on, 0, 0, 1, 2)
        eg.addWidget(QLabel("Output layout"), 1, 0)
        eg.addWidget(self.layout_combo, 1, 1)
        eg.addWidget(QLabel("Opset"), 2, 0)
        eg.addWidget(self.opset, 2, 1)
        eg.addWidget(self.simplify, 3, 1)
        eg.addWidget(self.half, 4, 1)
        eg.addWidget(self.dynamic, 5, 1)
        exp_only = QPushButton("Export an existing .pt…")
        exp_only.setIcon(icon("export"))
        exp_only.clicked.connect(self.export_existing)
        eg.setRowStretch(6, 1)
        eg.addWidget(exp_only, 7, 0, 1, 2, Qt.AlignmentFlag.AlignRight)
        bottom = QHBoxLayout()
        bottom.setSpacing(16)
        bottom.addWidget(abox, 1)
        bottom.addWidget(ebox, 1)
        root.addLayout(bottom)

        out = QHBoxLayout()
        self.out_dir = QLineEdit()
        self.out_dir.setPlaceholderText("Results folder (default: runs, next to the dataset folder)")
        ob = QPushButton()
        ob.setIcon(icon("folder"))
        ob.setToolTip("Choose the results folder")
        ob.clicked.connect(self._pick_out)
        self.run_name = QLineEdit()
        self.run_name.setPlaceholderText("Run name (optional)")
        out.setSpacing(8)
        save_cap = QLabel("Save to")
        theme.set_role(save_cap, "hint")
        out.addWidget(save_cap)
        out.addWidget(self.out_dir, 1)
        out.addWidget(ob)
        out.addWidget(self.run_name)
        root.addLayout(out)

        # --- run controls
        ctl = QHBoxLayout()
        ctl.setSpacing(8)
        self.gpu_btn = QPushButton("Check GPU")
        self.gpu_btn.setIcon(icon("gauge"))
        self.gpu_btn.clicked.connect(self.check_gpu)
        self.start_btn = QPushButton("Start training")
        theme.set_role(self.start_btn, "primary")
        self.start_btn.setIcon(icon("play", "on_accent"))
        self.start_btn.clicked.connect(self.start)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setIcon(icon("stop", "danger"))
        theme.set_role(self.stop_btn, "destructive")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        self.resume_btn = QPushButton("Resume a run…")
        self.resume_btn.setIcon(icon("rotate-ccw"))
        self.resume_btn.clicked.connect(self.resume)
        self.open_btn = QPushButton("Open results folder")
        self.open_btn.setIcon(icon("folder"))
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.last_save_dir)))
        for b in (self.gpu_btn, self.resume_btn, self.open_btn):
            ctl.addWidget(b)
        ctl.addStretch(1)
        ctl.addWidget(self.stop_btn)
        ctl.addWidget(self.start_btn)
        root.addSpacing(4)
        root.addLayout(ctl)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        theme.set_role(self.status, "status")
        root.addWidget(self.status)
        root.addWidget(self.progress)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setPlaceholderText("Training output appears here.")
        theme.set_role(self.log, "console")
        root.addWidget(self.log, 1)
        self._update_hints()

    # ------------------------------------------------------------ helpers

    def set_dataset(self, path: str) -> None:
        self.picker.set_path(path)

    def _dataset_changed(self, path: str):
        if not path:
            return
        try:
            info = base_dataset(path)
        except Exception as exc:  # noqa: BLE001
            self.ds_label.setText(f"Could not read dataset: {exc}")
            return
        self._yaml = str(info.yaml_path)
        self._aug_yaml = str(aug_yaml(info))
        self.task.setCurrentText(info.task)
        text = (f"{info.task}, {len(info.names)} classes, {len(info.train_images)} train / "
                f"{len(info.val_images)} val images")
        has_aug = Path(self._aug_yaml).exists()
        stale = stale_reason(info) if has_aug else ""
        self.use_aug.setEnabled(has_aug and not stale)
        self.use_aug.setChecked(has_aug and not stale)
        if stale:
            text += "\n⚠ Augmented copies not used: " + stale
        self.ds_label.setText(text)

    def _pick_out(self):
        d = QFileDialog.getExistingDirectory(self, "Results folder")
        if d:
            self.out_dir.setText(d)

    def _update_hints(self, *_):
        name = weight_name(self.family.currentText(), self.size.currentData(), self.task.currentText(),
                           self.pretrained.isChecked())
        have = (weights_dir() / name).exists() or not self.pretrained.isChecked()
        self.base_label.setText(name + ("" if have else "  (will be downloaded, you'll be asked first)"))
        self.batch.setValue(suggested_batch(self.size.currentData(), self.imgsz.currentData()))
        is26 = self.family.currentText() == "YOLO26"
        item = self.layout_combo.model().item(list(OUTPUT_LAYOUTS).index("end2end"))
        item.setEnabled(is26)
        if not is26 and self.layout_combo.currentData() == "end2end":
            self.layout_combo.setCurrentIndex(0)

    def _append(self, text: str):
        self.log.appendPlainText(text.rstrip())

    def config(self) -> TrainConfig:
        exp = ExportConfig(enabled=self.export_on.isChecked(), opset=self.opset.value(),
                           simplify=self.simplify.isChecked(), dynamic=self.dynamic.isChecked(),
                           half=self.half.isChecked(), output=self.layout_combo.currentData())
        ds = getattr(self, "_yaml", "")
        if ds and self.use_aug.isChecked() and self.use_aug.isEnabled():
            ds = self._aug_yaml
        base_yaml = getattr(self, "_yaml", "")
        project = self.out_dir.text().strip() or (str(Path(base_yaml).parent.parent / "runs") if base_yaml else "")
        cfg = TrainConfig(
            data=ds, task=self.task.currentText(), family=self.family.currentText(),
            size=self.size.currentData(), pretrained=self.pretrained.isChecked(),
            imgsz=self.imgsz.currentData(), epochs=self.epochs.value(), patience=self.patience.value(),
            batch=-1 if self.batch_auto.isChecked() else self.batch.value(),
            workers=self.workers.value(), device=self.device.currentData(), cache=self.cache.currentData(),
            amp=self.amp.isChecked(), project=project, name=self.run_name.text().strip(), export=exp,
        )
        for k, sp in self.hyp.items():
            setattr(cfg, k, sp.value())
        return cfg

    # ------------------------------------------------------------ deps

    def check_gpu(self):
        self.status.setText("Checking GPU…")
        info = deps.probe_environment()
        gpu = info.get("gpu") or "No NVIDIA GPU found by nvidia-smi"
        self.status.setText(f"GPU: {gpu}\nPyTorch: {info['cuda_msg']}")
        return info

    def _prepare_then(self, cfg: TrainConfig) -> None:
        """Ask once for everything that must be downloaded, install it, then launch."""
        info = self.check_gpu()
        want_gpu = cfg.device != "cpu"
        need_torch = want_gpu and not info["cuda_ok"] and bool(info.get("gpu"))
        if want_gpu and not info["cuda_ok"] and not info.get("gpu"):
            if QMessageBox.question(self, "No NVIDIA GPU found",
                                    "No NVIDIA GPU was found. Train on the CPU instead? It will be much slower.") \
                    != QMessageBox.StandardButton.Yes:
                return
            cfg.device = "cpu"
        packages = info.get("missing", [])
        base = weight_name(cfg.family, cfg.size, cfg.task, cfg.pretrained)
        need_base = cfg.pretrained and not cfg.resume_from and not (weights_dir() / base).exists()
        items = []
        if need_torch:
            items.append("PyTorch with CUDA for your NVIDIA GPU (about 3 GB, from download.pytorch.org)")
        if packages:
            items.append("Python packages from PyPI: " + ", ".join(packages))
        if need_base:
            items.append(f"Base model {base} (5 to 140 MB, from Ultralytics on GitHub)")
        if items:
            items.append("Small helper files Ultralytics fetches on first use, such as the font for its charts")
            text = ("To train, WeightMaker needs to download:\n\n• " + "\n• ".join(items)
                    + "\n\nDownload now?")
            if QMessageBox.question(self, "Download required files?", text) != QMessageBox.StandardButton.Yes:
                self.status.setText("Cancelled: nothing was downloaded.")
                return
        self._pending = cfg
        if need_torch or packages:
            self._set_running(True)
            self._append("Installing…")
            self._ithread = QThread(self)
            self._inst = _Installer(need_torch, packages)
            self._inst.moveToThread(self._ithread)
            self._ithread.started.connect(self._inst.run)
            self._inst.log.connect(self._append)
            self._inst.finished.connect(self._installed)
            self._ithread.start()
        else:
            self._launch(cfg)

    def _installed(self, ok: bool):
        self._ithread.quit()
        self._ithread.wait()
        self._set_running(False)
        info = self.check_gpu()
        if not ok or info.get("missing"):
            QMessageBox.critical(self, "Install failed", "Some downloads failed. See the log for details.")
            return
        if self._pending.device != "cpu" and not info["cuda_ok"]:
            QMessageBox.critical(self, "GPU not usable", info["cuda_msg"])
            return
        self._launch(self._pending)

    # ------------------------------------------------------------ run

    def start(self):
        if not getattr(self, "_yaml", ""):
            QMessageBox.warning(self, "No dataset", "Choose a dataset first.")
            return
        self._prepare_then(self.config())

    def resume(self):
        f, _ = QFileDialog.getOpenFileName(self, "Choose last.pt of an unfinished run", "", "PyTorch weights (last.pt *.pt)")
        if f:
            cfg = self.config()
            cfg.resume_from = f
            self._prepare_then(cfg)

    def _set_running(self, on: bool):
        self.start_btn.setEnabled(not on)
        self.resume_btn.setEnabled(not on)
        self.stop_btn.setEnabled(on)

    def _worker_process(self) -> QProcess:
        p = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONPATH", PKG_PARENT + os.pathsep + env.value("PYTHONPATH", ""))
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("YOLO_AUTOINSTALL", "False")  # never pip-install without asking
        env.insert("YOLO_VERBOSE", "True")
        p.setProcessEnvironment(env)
        p.setWorkingDirectory(str(weights_dir()))  # base models are cached here
        p.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        p.readyReadStandardOutput.connect(self._read)
        p.finished.connect(self._finished)
        p.errorOccurred.connect(self._process_error)
        # Fresh state per run, so a failed run never reports an older run's ONNX file.
        self._out_buf = b""
        self._stopped = False
        self._last_error = ""
        self.last_onnx = ""
        return p

    def _launch(self, cfg: TrainConfig):
        run_dir = app_data_dir() / "last_run"
        run_dir.mkdir(exist_ok=True)
        cfg_path = run_dir / "train_config.json"
        cfg_path.write_text(cfg.to_json(), encoding="utf-8")
        self.log.clear()
        self.progress.setRange(0, cfg.epochs)
        self.progress.setValue(0)
        self.proc = self._worker_process()
        self._set_running(True)
        self.status.setText("Starting…")
        self.proc.start(sys.executable, ["-m", "weightmaker.train.run", str(cfg_path)])

    def export_existing(self):
        f, _ = QFileDialog.getOpenFileName(self, "Choose trained weights", "", "PyTorch weights (*.pt)")
        if not f:
            return
        cfg = self.config()
        # CUDA PyTorch first, as for training: otherwise installing ultralytics
        # pulls the CPU-only torch from PyPI on Windows.
        if deps.missing(deps.TRAINING_PACKAGES) and not (
                deps.ensure_torch(self)
                and deps.ensure_packages(deps.TRAINING_PACKAGES, self, "ONNX export needs these packages.")):
            self.status.setText("Cancelled: export needs packages that were not installed.")
            return
        exp_path = app_data_dir() / "last_run" / "export.json"
        exp_path.parent.mkdir(exist_ok=True)
        from dataclasses import asdict
        exp_path.write_text(json.dumps(asdict(cfg.export)), encoding="utf-8")
        self.log.clear()
        self.proc = self._worker_process()
        self._set_running(True)
        self.status.setText("Exporting…")
        self.proc.start(sys.executable, ["-m", "weightmaker.train.run", "--export", f, str(exp_path), str(cfg.imgsz)])

    def stop(self):
        if self.proc and self.proc.state() != QProcess.ProcessState.NotRunning:
            self._stopped = True
            self.proc.kill()
            self._append("Stopped. Use 'Resume a run…' and pick weights/last.pt to continue.")

    def _read(self):
        # A read can end in the middle of a line (or of a UTF-8 character), so
        # keep the unfinished tail until the rest arrives; otherwise "@@" event
        # lines get cut in two and the progress/ONNX events are lost.
        self._out_buf += bytes(self.proc.readAllStandardOutput())
        *done, self._out_buf = self._out_buf.replace(b"\r", b"\n").split(b"\n")
        self._handle_lines(done)

    def _flush_output(self):
        if self.proc is not None:
            self._out_buf += bytes(self.proc.readAllStandardOutput())
        rest, self._out_buf = self._out_buf, b""
        self._handle_lines(rest.replace(b"\r", b"\n").split(b"\n"))

    def _handle_lines(self, raw_lines: list[bytes]):
        for raw in raw_lines:
            line = raw.decode("utf-8", "replace")
            if line.startswith("@@"):
                self._event(line)
            elif line.strip():
                self._append(line)

    def _event(self, line: str):
        kind, _, payload = line[2:].partition(" ")
        try:
            d = json.loads(payload)
        except ValueError:
            return
        if kind == "status":
            self.status.setText(d["message"])
        elif kind == "epoch":
            self.progress.setMaximum(d["epochs"])
            self.progress.setValue(d["epoch"])
            m = d.get("metrics", {})
            keys = [k for k in m if "mAP50-95" in k or "mAP50(" in k]
            self.status.setText(f"Epoch {d['epoch']}/{d['epochs']}  "
                                + "  ".join(f"{k.split('/')[-1]}={m[k]}" for k in keys))
            self.last_save_dir = d.get("save_dir", self.last_save_dir)
            self.open_btn.setEnabled(bool(self.last_save_dir))
        elif kind == "trained":
            self.last_save_dir = d["save_dir"]
            self.open_btn.setEnabled(True)
            self._append(f"Best weights: {d['best']}")
        elif kind == "exported":
            self.last_onnx = d["path"]
            self._append("ONNX file: " + d["path"])
            self._append("Inputs: " + json.dumps(d.get("inputs")))
            self._append("Outputs: " + json.dumps(d.get("outputs")))
            self.status.setText(f"Exported {d['path']} ({d.get('size_mb')} MB)")
            if not self.last_save_dir:
                self.last_save_dir = str(Path(d["path"]).parent)
                self.open_btn.setEnabled(True)
        elif kind == "error":
            self._last_error = d["message"]
            self.status.setText("Error: " + d["message"])

    def _process_error(self, err):
        if err == QProcess.ProcessError.FailedToStart:
            self._set_running(False)
            self.status.setText("Error: could not start the training worker.")
            QMessageBox.critical(self, "Training", f"Could not start {sys.executable}:\n{self.proc.errorString()}")

    def _finished(self, code: int, status):
        self._flush_output()
        self._set_running(False)
        if self._stopped:
            self.status.setText("Stopped.")
            return
        if code != 0 or status == QProcess.ExitStatus.CrashExit:
            msg = self._last_error or (f"The worker exited with code {code}. "
                                       "The log above shows what happened.")
            self.status.setText("Error: " + msg)
            QMessageBox.critical(self, "Training stopped with an error", msg)
            return
        msg = "Finished."
        if self.last_onnx:
            msg += f"\n\nONNX model:\n{self.last_onnx}"
        QMessageBox.information(self, "Training", msg)
