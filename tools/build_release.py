"""Build the update zip that the app's updater downloads.

    python tools/build_release.py v0.2.0 dist

Writes dist/WeightMaker-0.2.0.zip (top folder WeightMaker/, files tracked by git,
weightmaker/version.py stamped with the tag) and dist/WeightMaker-0.2.0.zip.sha256.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weightmaker.updater import version_from_tag  # noqa: E402

SKIP_PREFIXES = (".github/",)


def main(tag: str, out_dir: str) -> Path:
    version = version_from_tag(tag)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    zip_path = out / f"WeightMaker-{version}.zip"
    files = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, check=True).stdout
    names = [n for n in files.decode().split("\0") if n and not n.startswith(SKIP_PREFIXES)]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(names):
            path = ROOT / name
            if not path.is_file():
                continue
            if name == "weightmaker/version.py":
                data = path.read_text(encoding="utf-8")
                data = re.sub(r'__version__\s*=\s*["\'][^"\']*["\']', f'__version__ = "{version}"', data)
                z.writestr(f"WeightMaker/{name}", data)
            else:
                z.write(path, f"WeightMaker/{name}")
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    (out / (zip_path.name + ".sha256")).write_text(f"{digest}  {zip_path.name}\n", encoding="utf-8")
    print(f"Built {zip_path} ({zip_path.stat().st_size / 1e3:.0f} kB), sha256 {digest}")
    return zip_path


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
