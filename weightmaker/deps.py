"""Dependency checks and ask-before-download installs.

Nothing is ever downloaded without the user saying yes first. GUI callers get
a Yes/No dialog; headless callers pass ``confirm`` to decide themselves.

Hardware target: NVIDIA RTX 5070 (Blackwell, compute capability 12.0 / sm_120).
Blackwell needs a PyTorch build made with CUDA 12.8 or newer. Plain
``pip install torch`` on Windows gives a CPU-only build, so torch is installed
from the PyTorch CUDA wheel index instead.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from typing import Callable, Iterable

# GUESS: CUDA 12.8 is the oldest toolkit with sm_120 kernels. Which CUDA
# indexes carry the newest PyTorch changes over time, so they are tried newest
# first until one installs. A recent NVIDIA driver (570+) runs all of them.
TORCH_INDEX_URLS = [
    "https://download.pytorch.org/whl/cu132",
    "https://download.pytorch.org/whl/cu130",
    "https://download.pytorch.org/whl/cu128",
]

# pip spec -> import name, for specs whose import name differs.
_IMPORT_NAMES = {
    "opencv-python": "cv2",
    "opencv-python-headless": "cv2",
    "pyside6": "PySide6",
    "pyyaml": "yaml",
    "onnxruntime-gpu": "onnxruntime",
    "onnxslim": "onnxslim",
    "yt-dlp": "yt_dlp",
}

# Installed up front so Ultralytics never needs to auto-install mid-run (the
# worker sets YOLO_AUTOINSTALL=False so it can't download packages unasked).
TRAINING_PACKAGES = ["ultralytics>=8.4", "onnx>=1.12,<2", "onnxslim>=0.1.82", "onnxruntime-gpu"]
TORCH_PACKAGES = ["torch", "torchvision"]

ConfirmFn = Callable[[str, str], bool]

# Child processes started from the windowed app would each flash a console
# window on Windows without this flag.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    """subprocess.run with output captured as UTF-8 and no console window.

    ``text=True`` alone decodes with the Windows ANSI code page, and pip/torch
    print characters (progress bars, non-English paths) that code page can't
    decode, which raised UnicodeDecodeError and aborted the install.
    """
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", **kwargs.pop("env", {})}
    return subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace",
                          creationflags=_NO_WINDOW, env=env, **kwargs)


def _base_name(spec: str) -> str:
    for sep in ("[", "=", "<", ">", "!", "~", ";", " "):
        spec = spec.split(sep, 1)[0]
    return spec.strip().lower()


def import_name(spec: str) -> str:
    base = _base_name(spec)
    return _IMPORT_NAMES.get(base, base.replace("-", "_"))


def is_installed(spec: str) -> bool:
    return importlib.util.find_spec(import_name(spec)) is not None


def missing(packages: Iterable[str]) -> list[str]:
    return [p for p in packages if not is_installed(p)]


def _qt_confirm(parent) -> ConfirmFn:
    def ask(title: str, text: str) -> bool:
        from PySide6.QtWidgets import QMessageBox

        box = QMessageBox(parent)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(title)
        box.setText(text)
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.Yes)
        return box.exec() == QMessageBox.StandardButton.Yes

    return ask


def _default_confirm(parent) -> ConfirmFn:
    try:
        from PySide6.QtWidgets import QApplication

        if QApplication.instance() is not None:
            return _qt_confirm(parent)
    except ImportError:
        pass

    def ask_console(title: str, text: str) -> bool:
        print(f"\n{title}\n{text}")
        return input("Download and install? [y/N] ").strip().lower() in ("y", "yes")

    return ask_console


def pip_install(packages: list[str], index_url: str | None = None,
                log: Callable[[str], None] = print) -> bool:
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade", *packages]
    if index_url:
        cmd += ["--index-url", index_url]
    log("Running: " + " ".join(cmd))
    try:
        proc = _run(cmd)
    except OSError as exc:
        log(f"Could not run pip: {exc}")
        return False
    log(proc.stdout[-4000:])
    if proc.returncode != 0:
        log(proc.stderr[-4000:])
    importlib.invalidate_caches()
    return proc.returncode == 0


def ensure_packages(packages: list[str], parent=None, reason: str = "",
                    confirm: ConfirmFn | None = None,
                    index_url: str | None = None) -> bool:
    """Ask, then pip-install any of ``packages`` that are missing.

    Returns True when every package is importable afterwards.
    """
    todo = missing(packages)
    if not todo:
        return True
    confirm = confirm or _default_confirm(parent)
    text = (
        (reason + "\n\n" if reason else "")
        + "WeightMaker needs to download and install:\n\n  "
        + "\n  ".join(todo)
        + "\n\nDownload them now?"
    )
    if not confirm("Download required packages?", text):
        return False
    pip_install(todo, index_url=index_url)
    return not missing(packages)


# ---------------------------------------------------------------- GPU / torch

def nvidia_smi() -> str | None:
    """Return 'name, driver, memory' from nvidia-smi, or None if no NVIDIA GPU."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = _run([exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                   timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def torch_cuda_status() -> tuple[bool, str]:
    """(ok, message). ok means torch can actually run kernels on the GPU."""
    if not is_installed("torch"):
        return False, "PyTorch is not installed."
    import torch

    if not torch.cuda.is_available():
        hint = " (this is a CPU-only build)" if "+cpu" in torch.__version__ or torch.version.cuda is None else ""
        return False, f"PyTorch {torch.__version__} cannot see a CUDA GPU{hint}."
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    archs = torch.cuda.get_arch_list()
    if arch not in archs:
        return False, (f"{name} is {arch}, but this PyTorch build only has kernels for "
                       f"{', '.join(archs)}. Reinstall PyTorch with CUDA 12.8 or newer.")
    try:  # a real kernel launch catches 'no kernel image is available'
        (torch.ones(4, device="cuda") * 2).sum().item()
    except Exception as exc:  # noqa: BLE001
        return False, f"CUDA test on {name} failed: {exc}"
    vram = torch.cuda.get_device_properties(0).total_memory / 2**30
    return True, f"{name} ({arch}, {vram:.1f} GB), PyTorch {torch.__version__}, CUDA {torch.version.cuda}"


def ensure_cuda_torch(parent=None, confirm: ConfirmFn | None = None,
                      log: Callable[[str], None] = print) -> tuple[bool, str]:
    """Make sure a CUDA-capable PyTorch is installed, asking before downloading."""
    ok, msg = torch_cuda_status()
    if ok:
        return ok, msg
    if nvidia_smi() is None:
        return False, msg + " No NVIDIA GPU was found, so training will use the CPU."
    confirm = confirm or _default_confirm(parent)
    text = (f"{msg}\n\nWeightMaker can download the CUDA build of PyTorch for your "
            f"NVIDIA GPU (about 3 GB) from download.pytorch.org.\n\nDownload it now?")
    if not confirm("Download PyTorch with CUDA?", text):
        return False, msg
    for url in TORCH_INDEX_URLS:
        if pip_install(["--force-reinstall", *TORCH_PACKAGES], index_url=url, log=log):
            break
    # torch is already imported in this process if it was installed before;
    # the new build is only picked up by a fresh process.
    out = _run(
        [sys.executable, "-c", "from weightmaker.deps import torch_cuda_status as s; ok,m=s(); print(int(ok)); print(m)"],
        env={"PYTHONPATH": _pythonpath()},
    )
    lines = out.stdout.strip().splitlines() or ["0", out.stderr.strip()]
    return lines[0] == "1", "\n".join(lines[1:])


# ------------------------------------------------ combined plan for the GUI

def probe_environment() -> dict:
    """Check torch/CUDA and packages in a fresh process (sees new installs)."""
    code = (
        "import json; from weightmaker import deps as d; ok, msg = d.torch_cuda_status();"
        "print(json.dumps({'cuda_ok': ok, 'cuda_msg': msg, 'gpu': d.nvidia_smi(),"
        " 'missing': d.missing(d.TRAINING_PACKAGES)}))"
    )
    detail = ""
    try:
        out = _run([sys.executable, "-c", code], env={"PYTHONPATH": _pythonpath()}, timeout=300)
        detail = out.stderr.strip()[-500:]
        return json.loads(out.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError, OSError, subprocess.SubprocessError) as exc:
        detail = detail or str(exc)
        return {"cuda_ok": False, "cuda_msg": detail or "Checking PyTorch failed.", "gpu": nvidia_smi(),
                "missing": missing(TRAINING_PACKAGES)}


def _pythonpath() -> str:
    """This package's parent folder first, so a child process imports this copy."""
    from pathlib import Path

    here = str(Path(__file__).resolve().parent.parent)
    rest = os.environ.get("PYTHONPATH", "")
    return here + (os.pathsep + rest if rest else "")


def install(need_torch: bool, packages: list[str], log: Callable[[str], None] = print) -> bool:
    """Run installs the user already agreed to. Torch first, so ultralytics
    doesn't pull the CPU-only torch from PyPI."""
    ok = True
    if need_torch:
        ok = False
        for url in TORCH_INDEX_URLS:
            if pip_install(["--force-reinstall", *TORCH_PACKAGES], index_url=url, log=log):
                ok = True
                break
    if packages:
        ok = pip_install(packages, log=log) and ok
    return ok


def ensure_torch(parent=None, confirm: ConfirmFn | None = None,
                 log: Callable[[str], None] = print) -> bool:
    """Make sure PyTorch with working CUDA is installed, asking before any download.

    Does nothing if CUDA torch already works. If there is no NVIDIA GPU, a
    CPU build is acceptable: returns True when torch is importable at all.
    Used by the annotation tab (SAM / YOLOE pre-labelling) and training.
    Call this before installing ultralytics, so pip doesn't fetch CPU torch.
    """
    info = probe_environment()
    if info["cuda_ok"]:
        return True
    has_gpu = bool(info.get("gpu"))
    if not has_gpu and is_installed("torch"):
        return True
    confirm = confirm or _default_confirm(parent)
    if has_gpu:
        text = (f"{info['cuda_msg']}\n\nWeightMaker can download PyTorch built for your NVIDIA GPU "
                f"({info['gpu']}), about 3 GB from download.pytorch.org.\n\nDownload it now?")
        if not confirm("Download PyTorch with CUDA?", text):
            return False
        install(True, [], log=log)
        return bool(probe_environment()["cuda_ok"])
    text = ("No NVIDIA GPU was found. WeightMaker can download the CPU version of PyTorch "
            "(about 200 MB from PyPI). It works, but much more slowly.\n\nDownload it now?")
    if not confirm("Download PyTorch?", text):
        return False
    pip_install(TORCH_PACKAGES, log=log)
    return is_installed("torch")
