"""Find and stop the long jobs that the pages run in the background.

Closing WeightMaker (or restarting it for an update) while a download,
extraction, auto-label pass, augmentation, package install or training run is
still going used to tear the job down mid-write: Qt destroys a running QThread
with a fatal error, and a training worker was killed without a word. The main
window uses these helpers to ask first and then stop the jobs cleanly.

The pages are inspected by the attributes they already use, so a page needs no
extra code to take part:

* ``proc``      a QProcess (training / ONNX export worker)
* ``_worker``   a gui.worker.Worker QThread (download/extract, auto-label)
* ``_thread``   a QThread running a QObject worker with a ``cancel`` flag (augment)
* ``_ithread``  a QThread installing packages (train page)
"""
from __future__ import annotations

import warnings

from PySide6.QtCore import QProcess, QThread

# attribute -> what the user is told is running
_NAMES = {
    "proc": "a training or ONNX export run",
    "_ithread": "a package download",
    "_thread": "augmentation",
}
_WORKER_NAMES = {
    "VideoTab": "a video download or frame extraction",
    "AnnotateTab": "auto-labeling",
}


def _proc_running(p) -> bool:
    return isinstance(p, QProcess) and p.state() != QProcess.ProcessState.NotRunning


def _thread_running(t) -> bool:
    try:
        return isinstance(t, QThread) and t.isRunning()
    except RuntimeError:  # the C++ object was already deleted
        return False


def _disconnect(signal) -> None:
    with warnings.catch_warnings():  # PySide warns when nothing was connected
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            signal.disconnect()
        except (RuntimeError, TypeError):
            pass


def running_jobs(tabs) -> list[str]:
    """Plain-language names of the jobs that are running, one per job."""
    jobs: list[str] = []
    for tab in tabs:
        if _proc_running(getattr(tab, "proc", None)):
            jobs.append(_NAMES["proc"])
        if _thread_running(getattr(tab, "_worker", None)):
            jobs.append(_WORKER_NAMES.get(type(tab).__name__, "a background job"))
        for attr in ("_thread", "_ithread"):
            if _thread_running(getattr(tab, attr, None)):
                jobs.append(_NAMES[attr])
    return jobs


def stop_jobs(tabs, timeout_ms: int = 8000) -> list[str]:
    """Ask every running job to stop and wait for it.

    Completion handlers are disconnected first, so a stopped job doesn't pop up
    a "finished"/"failed" dialog while the app closes. Returns the names of the
    jobs that are still running after ``timeout_ms`` (empty when all stopped).
    """
    for tab in tabs:
        p = getattr(tab, "proc", None)
        if _proc_running(p):
            tab._stopped = True  # the train page then reports "Stopped." instead of an error
            p.kill()
        w = getattr(tab, "_worker", None)
        if _thread_running(w):
            _disconnect(w.done)
            _disconnect(w.failed)
            w.cancel()
        t = getattr(tab, "_thread", None)
        if _thread_running(t):
            obj = getattr(tab, "_worker", None)
            if obj is not None and not isinstance(obj, QThread):
                if hasattr(obj, "finished"):
                    _disconnect(obj.finished)
                obj.cancel = True
            t.quit()  # the event loop ends once the worker's run() returns
        it = getattr(tab, "_ithread", None)
        if _thread_running(it):
            inst = getattr(tab, "_inst", None)
            if inst is not None and hasattr(inst, "finished"):
                _disconnect(inst.finished)
            it.quit()

    for tab in tabs:
        p = getattr(tab, "proc", None)
        if _proc_running(p):
            p.waitForFinished(timeout_ms)
        for attr in ("_worker", "_thread", "_ithread"):
            t = getattr(tab, attr, None)
            if _thread_running(t):
                t.wait(timeout_ms)
    return running_jobs(tabs)
