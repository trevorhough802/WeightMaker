"""Update notifications in the main window.

Checks GitHub for a newer release shortly after start-up and every few hours
while the app is open (only a small version query; turn it off under Help).
Nothing is downloaded until the user says yes in the pop-up.
"""
from __future__ import annotations

from PySide6.QtCore import QObject, QSettings, QThread, QTimer, Signal
from PySide6.QtWidgets import QApplication, QMessageBox, QProgressDialog

from weightmaker import updater
from weightmaker.gui.worker import Worker
from weightmaker.version import __version__

CHECK_DELAY_MS = 4_000
CHECK_EVERY_MS = 6 * 60 * 60 * 1000


class _CheckThread(QThread):
    result = Signal(object, str)  # Release | None, error text

    def run(self) -> None:
        try:
            self.result.emit(updater.fetch_latest(), "")
        except Exception as e:
            self.result.emit(None, str(e))


class UpdateManager(QObject):
    def __init__(self, window) -> None:
        super().__init__(window)
        self.win = window
        self.settings = QSettings("WeightMaker", "WeightMaker")
        self._thread: _CheckThread | None = None
        self._worker: Worker | None = None
        self._staged = None  # staged folder waiting to be applied on exit
        self._prompting = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(lambda: self.check(manual=False))
        QApplication.instance().aboutToQuit.connect(self._apply_on_quit)

    # ------------------------------------------------------------------ settings
    @property
    def auto_check(self) -> bool:
        return str(self.settings.value("update/auto_check", "true")).lower() == "true"

    def set_auto_check(self, on: bool) -> None:
        self.settings.setValue("update/auto_check", "true" if on else "false")
        self.start()

    def start(self) -> None:
        if self.auto_check:
            QTimer.singleShot(CHECK_DELAY_MS, lambda: self.check(manual=False))
            self.timer.start(CHECK_EVERY_MS)
        else:
            self.timer.stop()

    # ------------------------------------------------------------------ check
    def check(self, manual: bool = True) -> None:
        if self._thread is not None or self._worker is not None or self._prompting or self._staged:
            if manual and self._staged:
                self._ask_restart()
            return
        if not manual and not self.auto_check:
            return
        self._thread = _CheckThread(self)
        self._thread.result.connect(lambda rel, err: self._checked(rel, err, manual))
        self._thread.finished.connect(self._thread_done)
        self._thread.start()
        if manual:
            self.win.statusBar().showMessage("Checking GitHub for updates…")

    def _thread_done(self) -> None:
        if self._thread is not None:
            self._thread.deleteLater()
            self._thread = None

    def _checked(self, rel, err: str, manual: bool) -> None:
        if err:
            if manual:
                QMessageBox.warning(self.win, "Check for updates", f"Couldn't check for updates.\n\n{err}")
            return
        if rel is None or not updater.is_newer(rel.version, __version__):
            if manual:
                QMessageBox.information(self.win, "Check for updates",
                                        f"You have the latest version ({__version__}).")
            return
        if not manual and self.settings.value("update/skipped", "") == rel.version:
            return
        self._offer(rel)

    # ------------------------------------------------------------------ ask, download, apply
    def _offer(self, rel) -> None:
        self._prompting = True
        try:
            box = QMessageBox(self.win)
            box.setIcon(QMessageBox.Icon.Information)
            box.setWindowTitle("Update available")
            size = f" (about {rel.zip_size / 1e6:.1f} MB)" if rel.zip_size else ""
            box.setText(f"WeightMaker {rel.version} is available. You have {__version__}.\n\n"
                        f"Download it from GitHub{size} and install it?")
            box.setInformativeText("Your projects, settings, model weights and installed packages are kept. "
                                   "If the new version needs new Python packages they are installed too.")
            if rel.notes:
                box.setDetailedText(rel.notes)
            yes = box.addButton("Download and install", QMessageBox.ButtonRole.AcceptRole)
            skip = box.addButton("Skip this version", QMessageBox.ButtonRole.RejectRole)
            box.addButton("Remind me later", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(yes)
            box.exec()
            clicked = box.clickedButton()
        finally:
            self._prompting = False
        if clicked is skip:
            self.settings.setValue("update/skipped", rel.version)
        elif clicked is yes:
            self._download(rel)

    def _download(self, rel) -> None:
        dlg = QProgressDialog(f"Downloading WeightMaker {rel.version}…", "Cancel", 0, 1000, self.win)
        dlg.setWindowTitle("Updating WeightMaker")
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)

        def work(progress, is_cancelled):
            zip_path = updater.download(rel, progress=progress, is_cancelled=is_cancelled)
            progress(1.0, "Unpacking…")
            return updater.stage(zip_path, rel.version)

        self._worker = w = Worker(work)
        w.progress.connect(lambda f, msg: (dlg.setValue(int(f * 1000)), dlg.setLabelText(msg)))
        dlg.canceled.connect(w.cancel)

        def finished_ok(staged):
            dlg.close()
            self._worker = None
            self._staged = staged
            self._ask_restart()

        def failed(err):
            dlg.close()
            self._worker = None
            if err.strip() != "Cancelled" and "Cancelled" not in err.splitlines()[0]:
                QMessageBox.warning(self.win, "Update failed",
                                    f"The update couldn't be downloaded. Nothing was changed.\n\n{err.splitlines()[0]}")

        w.done.connect(finished_ok)
        w.failed.connect(failed)
        w.finished.connect(w.deleteLater)
        w.start()
        dlg.show()

    def _busy_reason(self) -> str:
        """Something that a restart would interrupt, e.g. a training run."""
        from weightmaker.gui import jobs

        tabs = self.win.job_tabs() if hasattr(self.win, "job_tabs") else getattr(self.win, "extra_tabs", [])
        running = jobs.running_jobs(tabs)
        if not running:
            return ""
        what = ", ".join(running)
        return f"{what[0].upper()}{what[1:]} {'is' if len(running) == 1 else 'are'} running."

    def _ask_restart(self) -> None:
        busy = self._busy_reason()
        box = QMessageBox(self.win)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Update ready")
        text = "The update is downloaded. Restart WeightMaker now to finish installing it?"
        if busy:
            text += f"\n\n{busy} Restarting now would stop it."
        box.setText(text)
        now = box.addButton("Restart now", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("When I close WeightMaker", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(None if busy else now)
        box.exec()
        if box.clickedButton() is now:
            self._restart_now()
        else:
            self.win.statusBar().showMessage("Update downloaded; it installs when you close WeightMaker.")

    def _restart_now(self) -> None:
        # The restart prompt already said what is running, so don't ask again on close.
        self.win._close_confirmed = bool(self._busy_reason())
        if not self.win.close():  # a job may not stop in time; the window then stays open
            self.win._close_confirmed = False
            return
        self._launch(restart=True)
        QApplication.instance().quit()

    def _apply_on_quit(self) -> None:
        if self._staged is not None:
            self._launch(restart=False)

    def _launch(self, restart: bool) -> None:
        staged, self._staged = self._staged, None
        if staged is None:
            return
        try:
            updater.launch_apply(staged, restart=restart)
        except Exception as e:
            QMessageBox.warning(self.win, "Update failed", f"Couldn't start the updater: {e}")
