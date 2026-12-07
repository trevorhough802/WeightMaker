"""Run a long job off the GUI thread with progress reporting and cancel support."""

from __future__ import annotations

import traceback
from typing import Callable

from PySide6.QtCore import QThread, Signal


class Worker(QThread):
    progress = Signal(float, str)  # fraction 0..1, message
    done = Signal(object)  # result
    failed = Signal(str)  # error text

    def __init__(self, fn: Callable, *args, **kwargs) -> None:
        """``fn`` is called as fn(*args, progress=cb, is_cancelled=cb, **kwargs)."""
        super().__init__()
        self._fn, self._args, self._kwargs = fn, args, kwargs
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def is_cancelled(self) -> bool:
        return self._cancel

    def run(self) -> None:
        try:
            result = self._fn(*self._args, progress=self.progress.emit, is_cancelled=self.is_cancelled,
                              **self._kwargs)
        except Exception as exc:  # report every failure to the GUI
            if type(exc).__name__ == "Cancelled":
                self.failed.emit("Cancelled")
            else:
                self.failed.emit(f"{exc}\n\n{traceback.format_exc(limit=4)}")
            return
        self.done.emit(result)
