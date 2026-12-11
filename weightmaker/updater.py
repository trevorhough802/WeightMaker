"""Self-update from GitHub Releases.

This module uses only the standard library on purpose: the last step of an
update copies this file to a temporary folder and runs it there, after the app
has exited, so it can replace the app's files without importing them.

Flow (the GUI side lives in ``weightmaker.gui.update``):

1. ``fetch_latest()`` asks the GitHub API for the newest published release.
2. If its tag (``vX.Y.Z``) is newer than ``__version__`` the app asks the user.
3. ``download()`` fetches the release zip (the ``WeightMaker-X.Y.Z.zip`` asset
   built by ``.github/workflows/release.yml``, or GitHub's source zip when a
   release has no asset) and checks its SHA-256 when a ``.sha256`` asset exists.
4. ``stage()`` unpacks it next to the install and stamps the release version.
5. ``launch_apply()`` starts ``python updater.py apply ...`` detached; it waits
   for the app to exit, swaps the files (keeping a backup and rolling back on
   any error), installs new requirements if ``requirements.txt`` changed, and
   restarts the app.

Never touched: ``.venv``, your projects, settings and model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REPO = "trevorhough802/WeightMaker"
API_LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
ASSET_RE = re.compile(r"^WeightMaker-.*\.zip$", re.I)
USER_AGENT = "WeightMaker-updater"

INSTALL_ROOT = Path(__file__).resolve().parents[1]
# Top-level entries an update never replaces or deletes.
KEEP = {".venv", "venv", ".git", ".update", ".update_backup"}


class UpdateError(Exception):
    pass


# --------------------------------------------------------------------------- versions

def parse_version(text: str) -> tuple[int, ...]:
    """'v1.2.10' -> (1, 2, 10). Anything after the numbers (e.g. '-beta') is ignored."""
    m = re.match(r"^\s*v?(\d+(?:\.\d+)*)", text or "")
    if not m:
        raise ValueError(f"not a version: {text!r}")
    parts = [int(p) for p in m.group(1).split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def version_from_tag(tag: str) -> str:
    """'v1.2.0' -> '1.2.0' (numbers only, as written)."""
    m = re.match(r"^\s*v?(\d+(?:\.\d+)*)", tag or "")
    if not m:
        raise ValueError(f"not a version tag: {tag!r}")
    return m.group(1)


def is_newer(candidate: str, current: str) -> bool:
    try:
        return parse_version(candidate) > parse_version(current)
    except ValueError:
        return False


def current_version() -> str:
    text = (INSTALL_ROOT / "weightmaker" / "version.py").read_text(encoding="utf-8")
    m = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", text)
    return m.group(1) if m else "0"


# --------------------------------------------------------------------------- GitHub

@dataclass
class Release:
    tag: str
    version: str
    name: str
    notes: str
    page_url: str
    zip_url: str
    zip_size: int  # 0 when unknown (source zip)
    sha256_url: str | None


def _get(url: str, timeout: float = 15.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                               "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def release_from_json(data: dict) -> Release:
    tag = data.get("tag_name") or ""
    version = version_from_tag(tag)
    assets = data.get("assets") or []
    zip_asset = next((a for a in assets if ASSET_RE.match(a.get("name", ""))), None)
    sha = None
    if zip_asset:
        sha_name = zip_asset["name"] + ".sha256"
        sha = next((a["browser_download_url"] for a in assets if a.get("name") == sha_name), None)
    return Release(
        tag=tag, version=version, name=data.get("name") or tag, notes=(data.get("body") or "").strip(),
        page_url=data.get("html_url") or f"https://github.com/{REPO}/releases",
        zip_url=zip_asset["browser_download_url"] if zip_asset else data.get("zipball_url"),
        zip_size=int(zip_asset.get("size", 0)) if zip_asset else 0, sha256_url=sha)


def fetch_latest(timeout: float = 15.0) -> Release | None:
    """Newest published, non-prerelease release, or None if the repo has none yet."""
    try:
        data = json.loads(_get(API_LATEST, timeout))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise UpdateError(f"GitHub answered {e.code} {e.reason}") from e
    except (urllib.error.URLError, OSError) as e:
        raise UpdateError(f"Couldn't reach GitHub: {e}") from e
    if data.get("draft") or data.get("prerelease"):
        return None
    return release_from_json(data)


def check(current: str | None = None) -> Release | None:
    """Return the latest release if it is newer than ``current``, else None."""
    rel = fetch_latest()
    if rel and is_newer(rel.version, current or current_version()):
        return rel
    return None


# --------------------------------------------------------------------------- download & stage

def update_dir() -> Path:
    return INSTALL_ROOT / ".update"


def download(rel: Release, dest_dir: Path | None = None,
             progress: Callable[[float, str], None] | None = None,
             is_cancelled: Callable[[], bool] | None = None) -> Path:
    dest_dir = dest_dir or update_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"WeightMaker-{rel.version}.zip"
    req = urllib.request.Request(rel.zip_url, headers={"User-Agent": USER_AGENT})
    h = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
            total = int(r.headers.get("Content-Length") or rel.zip_size or 0)
            got = 0
            while True:
                if is_cancelled and is_cancelled():
                    raise UpdateError("Cancelled")
                chunk = r.read(256 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                got += len(chunk)
                if progress:
                    frac = got / total if total else 0.0
                    progress(min(frac, 1.0), f"Downloaded {got / 1e6:.1f} MB" + (f" of {total / 1e6:.1f} MB" if total else ""))
    except (urllib.error.URLError, OSError) as e:
        dest.unlink(missing_ok=True)
        raise UpdateError(f"Download failed: {e}") from e
    if rel.sha256_url:
        expected = _get(rel.sha256_url).decode().split()[0].strip().lower()
        if expected != h.hexdigest():
            dest.unlink(missing_ok=True)
            raise UpdateError("The downloaded update is corrupted (SHA-256 mismatch). Nothing was changed.")
    return dest


def stage(zip_path: Path, version: str, dest_dir: Path | None = None) -> Path:
    """Unpack the release zip and return the folder holding ``weightmaker/``."""
    dest_dir = dest_dir or zip_path.parent / "staged"
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            target = (dest_dir / info.filename).resolve()
            if not str(target).startswith(str(dest_dir.resolve())):
                raise UpdateError(f"Unsafe path in update zip: {info.filename}")
        z.extractall(dest_dir)
    root = dest_dir
    entries = [p for p in root.iterdir()]
    if len(entries) == 1 and entries[0].is_dir():  # GitHub zips have one top folder
        root = entries[0]
    if not (root / "weightmaker" / "__init__.py").exists():
        raise UpdateError("The update zip doesn't contain the WeightMaker app.")
    # The tag is the source of truth, so the app never offers the same release twice.
    (root / "weightmaker" / "version.py").write_text(
        '"""The app\'s version. Release builds overwrite this from the release tag (vX.Y.Z)."""\n\n'
        f'__version__ = "{version}"\n', encoding="utf-8")
    return root


# --------------------------------------------------------------------------- apply (runs after the app exits)

def _log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    try:
        with open(log_path(), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def log_path() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    p = Path(base) / "WeightMaker"
    p.mkdir(parents=True, exist_ok=True)
    return p / "update.log"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        SYNCHRONIZE, STILL_ACTIVE = 0x00100000, 259
        k = ctypes.windll.kernel32
        handle = k.OpenProcess(SYNCHRONIZE | 0x1000, False, pid)  # | PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            k.GetExitCodeProcess(handle, ctypes.byref(code))
            return code.value == STILL_ACTIVE
        finally:
            k.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_for_exit(pid: int, timeout: float = 120.0) -> None:
    end = time.time() + timeout
    while _pid_alive(pid):
        if time.time() > end:
            raise UpdateError("WeightMaker didn't close; update not applied.")
        time.sleep(0.3)
    time.sleep(0.5)  # let Windows release file handles


def _retry(fn, *args, tries: int = 10):
    for i in range(tries):
        try:
            return fn(*args)
        except PermissionError:  # antivirus / Explorer briefly holding a file
            if i == tries - 1:
                raise
            time.sleep(0.5)


def _remove(p: Path) -> None:
    if p.is_dir() and not p.is_symlink():
        _retry(shutil.rmtree, p)
    elif p.exists() or p.is_symlink():
        _retry(p.unlink)


def apply_files(src: Path, dst: Path, backup: Path) -> None:
    """Replace each top-level entry of ``dst`` that the release ships, keeping a backup.

    Folders in the release replace the old folder wholesale (so deleted modules
    really go away); files overwrite. Entries the release doesn't ship, and
    everything in ``KEEP``, are left alone. On any error the backup is restored.
    """
    if backup.exists():
        _remove(backup)
    backup.mkdir(parents=True)
    moved: list[str] = []
    added: list[str] = []
    try:
        for item in sorted(src.iterdir()):
            if item.name in KEEP or item.name == "__pycache__":
                continue
            target = dst / item.name
            if target.exists() or target.is_symlink():
                _retry(shutil.move, str(target), str(backup / item.name))
                moved.append(item.name)
            else:
                added.append(item.name)
            if item.is_dir():
                shutil.copytree(item, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            else:
                shutil.copy2(item, target)
    except Exception:
        _log("Error while copying files; restoring the previous version.")
        for name in added + moved:
            _remove(dst / name)
        for name in moved:
            shutil.move(str(backup / name), str(dst / name))
        raise


def _pip_install_requirements(python: str, root: Path) -> None:
    req = root / "requirements.txt"
    if not req.exists():
        return
    _log("requirements.txt changed; installing new requirements.")
    exe = Path(python)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        exe = exe.parent / "python.exe"
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    r = subprocess.run([str(exe), "-m", "pip", "install", "-r", str(req)], cwd=root,
                       capture_output=True, text=True, creationflags=flags)
    _log(r.stdout[-4000:] + r.stderr[-4000:])
    if r.returncode != 0:
        _log(f"pip failed with exit code {r.returncode}; the app may ask to install packages when it starts.")


def relaunch(python: str, root: Path) -> None:
    kwargs = {"cwd": str(root), "close_fds": True}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen([python, "-m", "weightmaker", "--updated"], **kwargs)


def apply(pid: int, src: Path, dst: Path, python: str, restart: bool) -> int:
    _log(f"Applying update from {src} to {dst} (waiting for pid {pid}).")
    try:
        wait_for_exit(pid)
        old_req = (dst / "requirements.txt").read_bytes() if (dst / "requirements.txt").exists() else b""
        apply_files(src, dst, dst / ".update_backup")
        new_req = (dst / "requirements.txt").read_bytes() if (dst / "requirements.txt").exists() else b""
        if new_req != old_req:
            _pip_install_requirements(python, dst)
        try:  # drop the downloaded zip and unpacked copy
            upd = (dst / ".update").resolve()
            _remove(upd if upd in src.resolve().parents else src)
        except OSError:
            pass
        _log("Update applied.")
        ok = True
    except Exception as e:  # never leave the user without a working app
        _log(f"Update failed: {e!r}")
        ok = False
    if restart:
        relaunch(python, dst)
    return 0 if ok else 1


def launch_apply(staged: Path, restart: bool, python: str | None = None, pid: int | None = None) -> None:
    """Start the detached helper that applies ``staged`` once this process exits."""
    tmp = Path(tempfile.mkdtemp(prefix="weightmaker-update-"))
    helper = tmp / "weightmaker_apply_update.py"
    shutil.copy2(__file__, helper)
    python = python or sys.executable
    args = [python, "-I", str(helper), "apply", "--pid", str(pid or os.getpid()), "--src", str(staged),
            "--dst", str(INSTALL_ROOT), "--python", python]
    if restart:
        args.append("--restart")
    kwargs = {"cwd": str(tmp), "close_fds": True}
    if sys.platform == "win32":
        kwargs["creationflags"] = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                                   | subprocess.CREATE_NO_WINDOW)
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(args, **kwargs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="WeightMaker updater")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("apply", help="(internal) apply a staged update after the app exits")
    a.add_argument("--pid", type=int, required=True)
    a.add_argument("--src", type=Path, required=True)
    a.add_argument("--dst", type=Path, required=True)
    a.add_argument("--python", required=True)
    a.add_argument("--restart", action="store_true")
    sub.add_parser("check", help="print the latest release and whether it is newer")
    ns = ap.parse_args(argv)
    if ns.cmd == "apply":
        return apply(ns.pid, ns.src, ns.dst, ns.python, ns.restart)
    rel = fetch_latest()
    cur = current_version()
    if rel is None:
        print(f"Installed {cur}; no releases published yet.")
    else:
        print(f"Installed {cur}; latest release {rel.version} ({'newer' if is_newer(rel.version, cur) else 'up to date'}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
