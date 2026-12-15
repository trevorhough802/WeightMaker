"""Video tab: create a named project folder, download a video, extract frames."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, QStandardPaths, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QRadioButton, QSpinBox, QVBoxLayout, QWidget,
)

from weightmaker import _consent
from weightmaker.annotate.project import TASKS, Project, safe_folder_name
from weightmaker.gui import theme
from weightmaker.gui.icons import icon
from weightmaker.gui.worker import Worker
from weightmaker.video.extract import ExtractSettings, extract_frames


def default_base_dir() -> str:
    docs = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation) or str(Path.home())
    return str(Path(docs) / "WeightMaker")


class VideoTab(QWidget):
    project_ready = Signal(object)  # Project

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.settings = QSettings("WeightMaker", "WeightMaker")
        self._worker: Worker | None = None

        # ---- project
        self.base_dir = QLineEdit(self.settings.value("base_dir", default_base_dir()))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_base)
        base_row = QHBoxLayout()
        base_row.addWidget(self.base_dir, 1)
        base_row.addWidget(browse)
        self.name = QLineEdit()
        self.name.setPlaceholderText("Folder name for this dataset, e.g. street_cars_day")
        self.name.textChanged.connect(self._update_target)
        self.base_dir.textChanged.connect(self._update_target)
        self.target = QLabel()
        theme.set_role(self.target, "hint")
        self.target.setWordWrap(True)
        self.task = QComboBox()
        self.task.addItems(["detect (boxes)", "segment (polygons)", "pose (keypoints)"])
        self.classes = QLineEdit("object")
        self.classes.setPlaceholderText("Comma-separated, e.g. car, person, bike (you can change these later)")
        pf = QFormLayout()
        pf.addRow("Save under", base_row)
        pf.addRow("Project name", self.name)
        pf.addRow("", self.target)
        pf.addRow("Task", self.task)
        pf.addRow("Classes", self.classes)
        proj_box = QGroupBox("Project")
        proj_box.setLayout(pf)

        # ---- source
        self.src_url = QRadioButton("YouTube or other video URL")
        self.src_file = QRadioButton("Video file on this computer")
        self.src_url.setChecked(True)
        self.url = QLineEdit()
        self.url.setPlaceholderText("https://www.youtube.com/watch?v=…")
        self.rights = QCheckBox("I own this video or have the rights/permission to download and use it")
        self.max_h = QComboBox()
        for label, h in (("1080p", 1080), ("720p", 720), ("1440p", 1440), ("2160p (4K)", 2160), ("Best available", 0)):
            self.max_h.addItem(label, h)
        self.file = QLineEdit()
        file_btn = QPushButton("Browse…")
        file_btn.clicked.connect(self._browse_file)
        file_row = QHBoxLayout()
        file_row.addWidget(self.file, 1)
        file_row.addWidget(file_btn)
        sf = QFormLayout()
        sf.addRow(self.src_url)
        sf.addRow("URL", self.url)
        sf.addRow("Max resolution", self.max_h)
        sf.addRow(self.rights)
        sf.addRow(self.src_file)
        sf.addRow("File", file_row)
        src_box = QGroupBox("Video source")
        src_box.setLayout(sf)

        # ---- extraction
        self.every = QDoubleSpinBox()
        self.every.setRange(0.01, 600)
        self.every.setDecimals(2)
        self.every.setValue(0.5)
        self.every.setSuffix(" s")
        self.start = QDoubleSpinBox()
        self.start.setRange(0, 10**6)
        self.start.setSuffix(" s")
        self.end = QDoubleSpinBox()
        self.end.setRange(0, 10**6)
        self.end.setSuffix(" s")
        self.end.setSpecialValueText("end of video")
        self.max_frames = QSpinBox()
        self.max_frames.setRange(0, 10**6)
        self.max_frames.setSpecialValueText("no limit")
        self.dedupe = QDoubleSpinBox()
        self.dedupe.setRange(0, 100)
        self.dedupe.setValue(4.0)
        self.dedupe.setSpecialValueText("off")
        self.dedupe.setToolTip("Skip frames that look almost the same as the last saved one. Higher skips more.")
        self.blur = QDoubleSpinBox()
        self.blur.setRange(0, 5000)
        self.blur.setSingleStep(10)
        self.blur.setSpecialValueText("off")
        self.blur.setToolTip("Skip blurry frames (Laplacian variance below this). Try 50–150.")
        self.max_side = QSpinBox()
        self.max_side.setRange(0, 8192)
        self.max_side.setSingleStep(64)
        self.max_side.setSpecialValueText("keep original")
        self.fmt = QComboBox()
        self.fmt.addItems(["jpg", "png"])
        self.quality = QSpinBox()
        self.quality.setRange(50, 100)
        self.quality.setValue(95)
        ef = QFormLayout()
        ef.addRow("Save one frame every", self.every)
        ef.addRow("Start at", self.start)
        ef.addRow("Stop at", self.end)
        ef.addRow("Max frames", self.max_frames)
        ef.addRow("Skip near-duplicates", self.dedupe)
        ef.addRow("Skip blurry frames", self.blur)
        ef.addRow("Resize longest side to", self.max_side)
        ef.addRow("Image format", self.fmt)
        ef.addRow("JPEG quality", self.quality)
        ext_box = QGroupBox("Frame extraction")
        ext_box.setLayout(ef)

        # ---- run
        self.go = QPushButton("Download and extract frames")
        theme.set_role(self.go, "primary")
        self.go.setIcon(icon("download", "on_accent"))
        self.go.clicked.connect(self.start_job)
        self.cancel = QPushButton("Cancel")
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(lambda: self._worker and self._worker.cancel())
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar_status = QLabel("Ready when you are.")
        theme.set_role(self.bar_status, "status")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        self.log.setPlaceholderText("Download and extraction progress appears here.")
        theme.set_role(self.log, "console")
        prog = QVBoxLayout()
        prog.setSpacing(6)
        prog.addWidget(self.bar_status)
        prog.addWidget(self.bar)
        run_row = QHBoxLayout()
        run_row.setSpacing(10)
        run_row.addLayout(prog, 1)
        run_row.addSpacing(12)
        run_row.addWidget(self.cancel)
        run_row.addWidget(self.go)

        for f in (pf, sf, ef):
            f.setHorizontalSpacing(14)
            f.setVerticalSpacing(10)
            f.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        cols = QHBoxLayout()
        cols.setSpacing(18)
        left = QVBoxLayout()
        left.setSpacing(4)
        left.addWidget(proj_box)
        left.addWidget(src_box)
        left.addStretch(1)
        right = QVBoxLayout()
        right.addWidget(ext_box)
        right.addStretch(1)
        cols.addLayout(left, 1)
        cols.addLayout(right, 1)
        activity = QLabel("ACTIVITY")
        theme.set_role(activity, "section")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        lay.addLayout(cols)
        lay.addSpacing(6)
        lay.addLayout(run_row)
        lay.addSpacing(4)
        lay.addWidget(activity)
        lay.addWidget(self.log, 1)

        self.src_url.toggled.connect(self._toggle_source)
        self._toggle_source()
        self._update_target()

    # --------------------------------------------------------------- helpers
    def _toggle_source(self) -> None:
        url = self.src_url.isChecked()
        for w in (self.url, self.max_h, self.rights):
            w.setEnabled(url)
        self.file.setEnabled(not url)
        self.go.setText("Download and extract frames" if url else "Extract frames")
        self.go.setIcon(icon("download" if url else "play", "on_accent"))

    def _update_target(self) -> None:
        try:
            folder = Path(self.base_dir.text()) / safe_folder_name(self.name.text())
            exists = (folder / "project.json").exists()
            self.target.setText(f"Saves to {folder}" + ("  ·  existing project, new frames are added" if exists else ""))
        except ValueError:
            self.target.setText("Enter a project name")

    def _browse_base(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Where should projects be saved?", self.base_dir.text())
        if d:
            self.base_dir.setText(d)

    def _browse_file(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Choose a video", "",
                                           "Videos (*.mp4 *.mkv *.webm *.mov *.avi *.m4v);;All files (*)")
        if f:
            self.file.setText(f)
            if not self.name.text():
                self.name.setText(Path(f).stem)

    def _settings(self) -> ExtractSettings:
        return ExtractSettings(
            every_seconds=self.every.value(), start_seconds=self.start.value(), end_seconds=self.end.value(),
            max_frames=self.max_frames.value(), dedupe_threshold=self.dedupe.value(),
            blur_threshold=self.blur.value(), max_side=self.max_side.value(), image_format=self.fmt.currentText(),
            jpeg_quality=self.quality.value(),
        )

    def _log(self, msg: str) -> None:
        self.log.appendPlainText(msg)

    # ------------------------------------------------------------------- run
    def start_job(self) -> None:
        try:
            safe_folder_name(self.name.text())
        except ValueError:
            QMessageBox.warning(self, "Project name", "Type a name for the project folder first.")
            return
        use_url = self.src_url.isChecked()
        if use_url:
            if not self.url.text().strip():
                QMessageBox.warning(self, "Video", "Paste a video URL first.")
                return
            if not self.rights.isChecked():
                QMessageBox.warning(self, "Video rights",
                                    "Please confirm you own the video or have permission to download it.")
                return
            from weightmaker.video.download import REQUIRED_PACKAGES

            if not _consent.ensure_packages(REQUIRED_PACKAGES, self,
                                            "yt-dlp downloads the video; Deno is the JavaScript runtime "
                                            "yt-dlp needs for YouTube; imageio-ffmpeg decodes the VP9/AV1 "
                                            "video YouTube uses for 1440p, 4K and 60 fps."):
                self._log("Download tools were not installed, so nothing was downloaded.")
                return
        else:
            if not Path(self.file.text()).is_file():
                QMessageBox.warning(self, "Video", "Choose a video file first.")
                return
            from weightmaker.video.extract import FFMPEG_PACKAGE, needs_ffmpeg

            if needs_ffmpeg(Path(self.file.text())):
                if not _consent.ensure_packages([FFMPEG_PACKAGE], self,
                                                "OpenCV cannot decode this video (it is probably VP9 or AV1). "
                                                "imageio-ffmpeg provides an ffmpeg that can."):
                    self._log("ffmpeg was not installed, so this video can't be read.")
                    return

        classes = [c.strip() for c in self.classes.text().split(",") if c.strip()] or ["object"]
        project = Project.create(self.base_dir.text(), self.name.text(), task=TASKS[self.task.currentIndex()],
                                 classes=classes)
        if use_url:
            project.source_url = self.url.text().strip()
            project.save()
        self.settings.setValue("base_dir", self.base_dir.text())
        self.settings.setValue("last_project", str(project.root))
        self._log(f"Project folder: {project.root}")

        settings = self._settings()
        url, max_h, local = self.url.text().strip(), self.max_h.currentData(), Path(self.file.text())

        self._download_failed = False

        def job(progress, is_cancelled):
            if use_url:
                from weightmaker.video.download import DownloadFailed, download_video

                self._download_failed = True  # cleared once the download succeeds
                try:
                    res = download_video(url, project.source_dir, max_h, progress, is_cancelled)
                except DownloadFailed as exc:
                    # Private/removed video, no internet, full disk...: updating yt-dlp won't help.
                    self._download_failed = exc.update_may_help
                    raise
                self._download_failed = False
                codec = f", {res.vcodec.split('.')[0]}" if res.vcodec else ""
                progress(0.0, f"Downloaded '{res.title}' ({res.width}x{res.height} @ {res.fps} fps{codec})")
                video = res.path
            else:
                video = local
            progress(0.0, f"Extracting frames from {video.name}…")
            return extract_frames(video, project.images_dir, settings, progress, is_cancelled)

        self._worker = Worker(job)
        self._last_msg = ""
        self._worker.progress.connect(self._on_progress)
        self._worker.done.connect(lambda stats: self._on_done(project, stats))
        self._worker.failed.connect(self._on_failed)
        self.go.setEnabled(False)
        self.cancel.setEnabled(True)
        self.bar_status.setText("Starting…")
        self._worker.start()

    def _on_progress(self, frac: float, msg: str) -> None:
        self.bar.setValue(int(frac * 1000))
        # Log state changes, not every progress tick.
        key = msg.split("…")[0].split(" ")[0]
        if key != self._last_msg or msg.startswith(("Downloaded", "Done", "Extracting")):
            self._log(msg)
            self._last_msg = key
        self.bar_status.setText(msg[:160])

    def _on_done(self, project: Project, stats) -> None:
        self.go.setEnabled(True)
        self.cancel.setEnabled(False)
        self._log(f"Saved {stats.saved} frames to {project.images_dir} "
                  f"(skipped {stats.skipped_duplicate} near-duplicates, {stats.skipped_blurry} blurry"
                  + (f", kept {stats.skipped_existing} frames already in the project" if stats.skipped_existing else "")
                  + ").")
        self.bar.setValue(1000)
        self.bar_status.setText(f"Done. Saved {stats.saved} frames.")
        self.project_ready.emit(project)

    def _on_failed(self, msg: str) -> None:
        self.go.setEnabled(True)
        self.cancel.setEnabled(False)
        self._log(f"Failed: {msg}")
        self.bar.setValue(0)
        self.bar_status.setText("Cancelled." if msg == "Cancelled" else "Stopped with an error. See the activity log.")
        if msg == "Cancelled":
            return
        if getattr(self, "_download_failed", False):
            self._offer_ytdlp_update(msg.split("\n\n")[0])
        else:
            QMessageBox.warning(self, "Video", msg.split("\n\n")[0])

    def _offer_ytdlp_update(self, error: str) -> None:
        """YouTube changes often and an old yt-dlp is the usual reason a download
        fails, but yt-dlp is only installed when missing, never updated. Offer
        the update (asking first, as for every download)."""
        from importlib.metadata import PackageNotFoundError, version

        try:
            current = version("yt-dlp")
        except PackageNotFoundError:
            current = "unknown"
        text = (f"{error}\n\nYouTube changes often, and an out-of-date yt-dlp (yours is {current}) is the "
                "most common reason downloads fail.\n\nDownload the newest yt-dlp from PyPI now? "
                "Restart WeightMaker afterwards, then try again.")
        if QMessageBox.question(self, "Download failed", text) != QMessageBox.StandardButton.Yes:
            return
        from PySide6.QtGui import QGuiApplication

        from weightmaker import deps

        self._log(f"Updating yt-dlp (installed: {current})…")
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            ok = deps.pip_install(["yt-dlp[default]"], log=lambda m: self._log(m.strip()) if m.strip() else None)
        finally:
            QGuiApplication.restoreOverrideCursor()
        if ok:
            QMessageBox.information(self, "yt-dlp updated",
                                    "yt-dlp is up to date. Restart WeightMaker, then start the download again.")
        else:
            QMessageBox.warning(self, "yt-dlp update failed", "The update failed. See the activity log.")
