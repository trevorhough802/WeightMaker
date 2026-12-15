"""Record unexpected errors so they are never silently lost.

run.bat starts the app with pythonw.exe, which has no console: sys.stderr is
None there, so a Python exception raised inside a Qt slot (a button click, a
timer) used to vanish without a trace and the click just "did nothing".

install() routes those exceptions to ``%LOCALAPPDATA%/WeightMaker/logs/errors.log``
and, when a GUI is running, shows a short message pointing at that file. It
also turns on faulthandler, so a hard crash in native code (Qt, OpenCV, CUDA)
leaves a stack trace in ``crash.log`` instead of the window just disappearing.
"""

from __future__ import annotations

import datetime as _dt
import faulthandler
import os
import sys
import traceback
from pathlib import Path
from typing import Callable

MAX_LOG_BYTES = 1_000_000  # rotate to errors.log.1 past this size

_crash_file = None  # kept open for faulthandler for the life of the process
_showing = False  # guards against a dialog per exception when errors repeat


def log_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "WeightMaker" / "logs"


def write_error(exc_type, exc, tb, where: Path | None = None) -> Path | None:
    """Append one traceback to errors.log. Returns the log path, or None if it can't be written."""
    path = (where or log_dir()) / "errors.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > MAX_LOG_BYTES:
            os.replace(path, path.with_name("errors.log.1"))
        from weightmaker.version import __version__

        text = "".join(traceback.format_exception(exc_type, exc, tb))
        stamp = _dt.datetime.now().isoformat(timespec="seconds")
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"--- {stamp}  WeightMaker {__version__}  Python {sys.version.split()[0]}\n{text}\n")
        return path
    except Exception:
        return None


def _default_notify(summary: str, log_path: Path | None) -> None:
    from PySide6.QtWidgets import QApplication, QMessageBox

    if QApplication.instance() is None:
        return
    where = f"\n\nDetails were saved to:\n{log_path}" if log_path else ""
    QMessageBox.critical(QApplication.activeWindow(), "Something went wrong",
                         f"WeightMaker hit an unexpected error:\n\n{summary}{where}\n\n"
                         "Your project files were not changed by this message. You can keep working, "
                         "or restart WeightMaker if things look wrong.")


def make_hook(notify: Callable[[str, Path | None], None] = _default_notify, where: Path | None = None):
    def hook(exc_type, exc, tb):
        global _showing
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        log_path = write_error(exc_type, exc, tb, where)
        if sys.stderr is not None:  # still show it when run from a console
            traceback.print_exception(exc_type, exc, tb, file=sys.stderr)
        if _showing:
            return
        _showing = True
        try:
            summary = f"{exc_type.__name__}: {exc}"[:500]
            notify(summary, log_path)
        except Exception:
            pass
        finally:
            _showing = False

    return hook


def install() -> None:
    """Install the exception hook and faulthandler. Safe to call more than once."""
    global _crash_file
    sys.excepthook = make_hook()
    if _crash_file is None:
        try:
            d = log_dir()
            d.mkdir(parents=True, exist_ok=True)
            _crash_file = open(d / "crash.log", "a", encoding="utf-8")
            faulthandler.enable(_crash_file)
        except Exception:
            _crash_file = None
