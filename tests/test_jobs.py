"""Closing the app while background jobs run: ask first, then stop them cleanly."""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtCore import QObject, QProcess, QThread, Signal  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from weightmaker.gui import jobs  # noqa: E402
from weightmaker.gui.worker import Worker  # noqa: E402


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from PySide6.QtCore import QSettings

    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path_factory.mktemp("settings")))
    return QApplication.instance() or QApplication([])


def _until_cancelled(progress, is_cancelled):
    while not is_cancelled():
        time.sleep(0.01)
    raise type("Cancelled", (Exception,), {})()


class FakeTab(QObject):
    pass


class AnnotateTab(FakeTab):  # named like the real page, for the job name
    pass


class _AugWorker(QObject):
    finished = Signal(int, str)

    def __init__(self):
        super().__init__()
        self.cancel = False

    def run(self):
        while not self.cancel:
            time.sleep(0.01)
        self.finished.emit(0, "")


def test_idle_tabs_have_no_jobs(app):
    tab = FakeTab()
    tab.proc, tab._worker, tab._thread = None, None, None
    assert jobs.running_jobs([tab, FakeTab()]) == []
    assert jobs.stop_jobs([tab]) == []


def test_worker_thread_is_cancelled_without_callbacks(app):
    tab = AnnotateTab()
    tab._worker = Worker(_until_cancelled)
    calls = []
    tab._worker.done.connect(lambda r: calls.append(("done", r)))
    tab._worker.failed.connect(lambda m: calls.append(("failed", m)))
    tab._worker.start()
    assert jobs.running_jobs([tab]) == ["auto-labeling"]
    assert jobs.stop_jobs([tab], 5000) == []
    assert not tab._worker.isRunning()
    app.processEvents()
    assert calls == []  # no "failed: Cancelled" dialog while closing


def test_moved_to_thread_worker_is_stopped(app):
    tab = FakeTab()
    tab._thread = QThread(tab)
    tab._worker = _AugWorker()
    tab._worker.moveToThread(tab._thread)
    tab._thread.started.connect(tab._worker.run)
    done = []
    tab._worker.finished.connect(lambda n, e: done.append(n))
    tab._thread.start()
    deadline = time.time() + 5
    while not tab._thread.isRunning() and time.time() < deadline:
        time.sleep(0.01)
    assert jobs.running_jobs([tab]) == ["augmentation"]
    assert jobs.stop_jobs([tab], 5000) == []
    app.processEvents()
    assert done == []


def test_training_process_is_killed(app):
    tab = FakeTab()
    tab._stopped = False
    tab.proc = QProcess(tab)
    tab.proc.start(sys.executable, ["-c", "import time; time.sleep(60)"])
    assert tab.proc.waitForStarted(10000)
    assert jobs.running_jobs([tab]) == ["a training or ONNX export run"]
    assert jobs.stop_jobs([tab], 10000) == []
    assert tab._stopped is True


def test_job_that_ignores_cancel_is_reported(app):
    tab = FakeTab()
    tab._worker = Worker(lambda progress, is_cancelled: time.sleep(0.5))
    tab._worker.start()
    assert jobs.stop_jobs([tab], 10) == ["a background job"]
    tab._worker.wait(5000)


def test_close_asks_and_stops_jobs(app, monkeypatch):
    from weightmaker.app import MainWindow

    win = MainWindow()
    win.show()
    worker = Worker(_until_cancelled)
    win.annotate_tab._worker = worker
    worker.start()
    asked = []

    def answer(reply):
        def fake(*a, **k):
            asked.append(a[2] if len(a) > 2 else "")
            return reply
        return fake

    monkeypatch.setattr(QMessageBox, "question", staticmethod(answer(QMessageBox.StandardButton.No)))
    assert win.close() is False
    assert worker.isRunning() and win.isVisible()
    assert "auto-labeling" in asked[0].lower()

    monkeypatch.setattr(QMessageBox, "question", staticmethod(answer(QMessageBox.StandardButton.Yes)))
    assert win.close() is True
    assert not worker.isRunning()


def test_close_without_jobs_does_not_ask(app, monkeypatch):
    from weightmaker.app import MainWindow

    win = MainWindow()
    win.show()
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: pytest.fail("asked")))
    assert win.close() is True


def test_update_restart_reason_names_jobs(app):
    from weightmaker.app import MainWindow

    win = MainWindow()
    assert win.updates._busy_reason() == ""
    worker = Worker(_until_cancelled)
    win.video_tab._worker = worker
    worker.start()
    try:
        assert win.updates._busy_reason() == "A video download or frame extraction is running."
    finally:
        worker.cancel()
        worker.wait(5000)
