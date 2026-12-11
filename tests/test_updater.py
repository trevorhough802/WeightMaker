import hashlib
import http.server
import subprocess
import sys
import threading
import time
import zipfile
from functools import partial
from pathlib import Path

import pytest

from weightmaker import updater

ROOT = Path(__file__).resolve().parents[1]


def test_versions():
    assert updater.is_newer("v0.2.0", "0.1.0")
    assert updater.is_newer("v0.10.0", "0.9.3")
    assert not updater.is_newer("v0.1.0", "0.1")
    assert not updater.is_newer("v0.1.0", "0.1.0")
    assert not updater.is_newer("nightly", "0.1.0")
    assert updater.version_from_tag("v1.2.0") == "1.2.0"


def test_release_from_json_prefers_built_asset():
    data = {"tag_name": "v0.3.0", "body": "notes", "html_url": "page", "zipball_url": "src.zip",
            "assets": [{"name": "WeightMaker-0.3.0.zip", "browser_download_url": "a.zip", "size": 1234},
                       {"name": "WeightMaker-0.3.0.zip.sha256", "browser_download_url": "a.sha"}]}
    rel = updater.release_from_json(data)
    assert (rel.version, rel.zip_url, rel.sha256_url, rel.zip_size) == ("0.3.0", "a.zip", "a.sha", 1234)
    rel = updater.release_from_json({"tag_name": "v0.3.0", "zipball_url": "src.zip", "assets": []})
    assert rel.zip_url == "src.zip" and rel.sha256_url is None


def _fake_install(root: Path) -> Path:
    (root / "weightmaker").mkdir(parents=True)
    (root / "weightmaker" / "__init__.py").write_text("")
    (root / "weightmaker" / "old_module.py").write_text("x = 1\n")
    (root / "weightmaker" / "version.py").write_text('__version__ = "0.1.0"\n')
    (root / "requirements.txt").write_text("PyYAML>=6\n")
    (root / ".venv").mkdir()
    (root / ".venv" / "keep.txt").write_text("venv")
    (root / "my_notes.txt").write_text("user file")
    return root


def test_build_stage_and_apply(tmp_path):
    from tools.build_release import main as build

    zip_path = build("v9.8.7", str(tmp_path / "dist"))
    assert zip_path.name == "WeightMaker-9.8.7.zip"
    digest = (tmp_path / "dist" / (zip_path.name + ".sha256")).read_text().split()[0]
    assert digest == hashlib.sha256(zip_path.read_bytes()).hexdigest()
    with zipfile.ZipFile(zip_path) as z:
        assert '__version__ = "9.8.7"' in z.read("WeightMaker/weightmaker/version.py").decode()
        assert not any(n.startswith("WeightMaker/.github/") for n in z.namelist())

    staged = updater.stage(zip_path, "9.8.7", tmp_path / "staged")
    install = _fake_install(tmp_path / "install")
    updater.apply_files(staged, install, install / ".update_backup")
    assert '"9.8.7"' in (install / "weightmaker" / "version.py").read_text()
    assert (install / "weightmaker" / "updater.py").exists()
    assert not (install / "weightmaker" / "old_module.py").exists()  # folder replaced wholesale
    assert (install / ".update_backup" / "weightmaker" / "old_module.py").exists()
    assert (install / ".venv" / "keep.txt").read_text() == "venv"
    assert (install / "my_notes.txt").read_text() == "user file"


def test_apply_rolls_back_on_error(tmp_path, monkeypatch):
    src = tmp_path / "src"
    (src / "weightmaker").mkdir(parents=True)
    (src / "weightmaker" / "__init__.py").write_text("# new")
    (src / "README.md").write_text("new")
    install = _fake_install(tmp_path / "install")
    (install / "README.md").write_text("old")
    real_copy2 = updater.shutil.copy2

    def boom(a, b, *args, **kw):
        if Path(a).name == "README.md":
            raise OSError("disk full")
        return real_copy2(a, b, *args, **kw)

    monkeypatch.setattr(updater.shutil, "copy2", boom)
    with pytest.raises(OSError):
        updater.apply_files(src, install, install / ".update_backup")
    assert (install / "README.md").read_text() == "old"
    assert (install / "weightmaker" / "old_module.py").exists()
    assert (install / "weightmaker" / "__init__.py").read_text() == ""


def test_stage_rejects_unsafe_zip(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../evil.txt", "x")
    with pytest.raises(updater.UpdateError):
        updater.stage(bad, "1.0.0", tmp_path / "staged")


def test_download_checks_sha256(tmp_path):
    payload = tmp_path / "srv"
    payload.mkdir()
    (payload / "u.zip").write_bytes(b"zipdata" * 1000)
    (payload / "good.sha256").write_text(hashlib.sha256(b"zipdata" * 1000).hexdigest() + "  u.zip\n")
    (payload / "bad.sha256").write_text("0" * 64 + "\n")
    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(payload))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        rel = updater.Release("v1.0.0", "1.0.0", "", "", "", f"{base}/u.zip", 0, f"{base}/good.sha256")
        seen = []
        out = updater.download(rel, tmp_path / "dl", progress=lambda f, m: seen.append(f))
        assert out.read_bytes() == b"zipdata" * 1000 and seen[-1] == 1.0
        rel.sha256_url = f"{base}/bad.sha256"
        with pytest.raises(updater.UpdateError, match="SHA-256"):
            updater.download(rel, tmp_path / "dl2")
        assert not list((tmp_path / "dl2").glob("*.zip"))
    finally:
        srv.shutdown()


def test_helper_waits_for_app_then_applies(tmp_path, monkeypatch):
    """Runs the detached helper exactly as the app does, against a fake running app."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    from tools.build_release import main as build

    install = _fake_install(tmp_path / "install")
    staged = updater.stage(build("v9.9.9", str(tmp_path / "dist")), "9.9.9", install / ".update" / "staged")
    fake_app = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1.5)"])
    monkeypatch.setattr(updater, "INSTALL_ROOT", install)
    updater.launch_apply(staged, restart=False, pid=fake_app.pid)
    time.sleep(0.5)
    assert '"0.1.0"' in (install / "weightmaker" / "version.py").read_text()  # still waiting
    fake_app.wait()
    for _ in range(100):
        if '"9.9.9"' in (install / "weightmaker" / "version.py").read_text():
            break
        time.sleep(0.1)
    for _ in range(50):
        if not (install / ".update").exists():
            break
        time.sleep(0.1)
    assert '"9.9.9"' in (install / "weightmaker" / "version.py").read_text()
    assert not (install / ".update").exists()
    log = (tmp_path / "appdata" / "WeightMaker" / "update.log").read_text()
    assert "Update applied." in log


def test_main_window_offers_newer_release(tmp_path, monkeypatch):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    from weightmaker.app import MainWindow
    from weightmaker.gui import update as gui_update

    rel = updater.Release("v99.0.0", "99.0.0", "", "notes", "", "x.zip", 0, None)
    monkeypatch.setattr(updater, "fetch_latest", lambda: rel)
    offered = []
    monkeypatch.setattr(gui_update.UpdateManager, "_offer", lambda self, r: offered.append(r))
    win = MainWindow()
    labels = [a.text() for a in win.menuBar().actions()[-1].menu().actions()]
    assert "Check for updates…" in labels and "Check for updates automatically" in labels
    win.updates.check(manual=False)
    for _ in range(100):
        app.processEvents()
        if offered:
            break
        time.sleep(0.02)
    assert offered == [rel]

    # A skipped version isn't offered again automatically.
    offered.clear()
    win.updates.settings.setValue("update/skipped", "99.0.0")
    win.updates.check(manual=False)
    for _ in range(30):
        app.processEvents()
        time.sleep(0.02)
    assert offered == []

    # A staged update is handed to the helper when the app quits.
    launched = []
    monkeypatch.setattr(updater, "launch_apply", lambda staged, restart: launched.append((staged, restart)))
    win.updates._staged = tmp_path
    win.updates._apply_on_quit()
    assert launched == [(tmp_path, False)]
    win.close()
