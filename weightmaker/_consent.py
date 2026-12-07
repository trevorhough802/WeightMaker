"""Ask-before-download helper used by the video and annotation tabs.

The shared implementation lives in ``weightmaker.deps`` (owned by the
training side of the app). When that module is present we delegate to it, so
every download in the app goes through one consent dialog. When it is not
present (for example running this branch on its own) we use a small local
fallback with the same behaviour: list the packages, ask Yes/No, and only then
run pip for the current interpreter.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys

# Pip spec -> importable module name, for the packages this side of the app uses.
MODULE_FOR_SPEC = {
    "yt-dlp[default]": "yt_dlp",
    "yt-dlp": "yt_dlp",
    "yt-dlp-ejs": "yt_dlp_ejs",
    "deno": "deno",
    "ultralytics": "ultralytics",
    "opencv-python": "cv2",
    "clip @ https://github.com/ultralytics/CLIP/archive/refs/heads/main.zip": "clip",
}


def _module_name(spec: str) -> str:
    if spec in MODULE_FOR_SPEC:
        return MODULE_FOR_SPEC[spec]
    base = spec.split("[")[0]
    for sep in ("==", ">=", "<=", "~=", ">", "<"):
        base = base.split(sep)[0]
    return base.strip().replace("-", "_")


def missing(packages: list[str]) -> list[str]:
    """Return the pip specs whose module can't be imported."""
    return [p for p in packages if importlib.util.find_spec(_module_name(p)) is None]


def ensure_packages(packages: list[str], parent=None, reason: str = "") -> bool:
    """Make sure ``packages`` are importable, asking the user before installing.

    Returns True when everything is importable afterwards.
    """
    need = missing(packages)
    if not need:
        return True
    try:
        from weightmaker import deps  # type: ignore[attr-defined]

        if hasattr(deps, "ensure_packages"):
            return bool(deps.ensure_packages(need, parent=parent, reason=reason))
    except ImportError:
        pass
    return _fallback_install(need, parent, reason)


def ensure_torch(parent=None) -> bool:
    """Make sure a CUDA-capable PyTorch is installed (needed for model-assisted labeling)."""
    try:
        from weightmaker import deps  # type: ignore[attr-defined]

        for name in ("ensure_torch", "ensure_torch_cuda"):
            if hasattr(deps, name):
                return bool(getattr(deps, name)(parent))
    except ImportError:
        pass
    if importlib.util.find_spec("torch") is not None:
        return True
    # RTX 50-series (Blackwell, sm_120) needs CUDA 12.8 or newer wheels.
    return _fallback_install(
        ["torch", "torchvision"],
        parent,
        "PyTorch with CUDA 12.8 (needed for RTX 50-series GPUs) runs the labeling models.",
        extra_args=["--index-url", "https://download.pytorch.org/whl/cu128"],
    )


def _fallback_install(need: list[str], parent, reason: str, extra_args: list[str] | None = None) -> bool:
    from PySide6.QtCore import QEventLoop, QProcess
    from PySide6.QtWidgets import QMessageBox, QPlainTextEdit, QDialog, QVBoxLayout, QPushButton

    text = "WeightMaker needs to download and install:\n\n  " + "\n  ".join(need)
    if reason:
        text += f"\n\nWhy: {reason}"
    text += "\n\nDownload and install now?"
    answer = QMessageBox.question(parent, "Download required", text,
                                  QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
    if answer != QMessageBox.Yes:
        return False

    dlg = QDialog(parent)
    dlg.setWindowTitle("Installing…")
    dlg.resize(700, 400)
    log = QPlainTextEdit(dlg)
    log.setReadOnly(True)
    close_btn = QPushButton("Close", dlg)
    close_btn.setEnabled(False)
    close_btn.clicked.connect(dlg.accept)
    lay = QVBoxLayout(dlg)
    lay.addWidget(log)
    lay.addWidget(close_btn)

    proc = QProcess(dlg)
    proc.setProcessChannelMode(QProcess.MergedChannels)
    proc.readyReadStandardOutput.connect(
        lambda: log.appendPlainText(bytes(proc.readAllStandardOutput()).decode(errors="replace").rstrip()))
    loop = QEventLoop()
    proc.finished.connect(loop.quit)
    args = ["-m", "pip", "install", "--upgrade", *need, *(extra_args or [])]
    log.appendPlainText(f"> {sys.executable} {' '.join(args)}")
    dlg.show()
    proc.start(sys.executable, args)
    loop.exec()
    ok = proc.exitCode() == 0
    log.appendPlainText("\nDone." if ok else f"\npip failed with exit code {proc.exitCode()}.")
    close_btn.setEnabled(True)
    dlg.exec()
    importlib.invalidate_caches()
    return ok and not missing(need)
