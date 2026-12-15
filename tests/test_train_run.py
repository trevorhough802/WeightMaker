"""Worker helpers that don't need Ultralytics or a GPU."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from weightmaker.train import run


def test_pick_weights_prefers_best(tmp_path):
    w = tmp_path / "weights"
    w.mkdir()
    (w / "last.pt").write_bytes(b"x")
    assert run.pick_weights(tmp_path).name == "last.pt"
    (w / "best.pt").write_bytes(b"x")
    assert run.pick_weights(tmp_path).name == "best.pt"


def test_pick_weights_nothing_saved(tmp_path):
    assert not run.pick_weights(tmp_path).exists()


class OutOfMemoryError(RuntimeError):
    pass


def test_friendly_error_hints():
    assert "smaller batch" in run.friendly_error(OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB"))
    msg = run.friendly_error(ValueError("Invalid CUDA 'device=0' requested. torch.cuda.is_available(): False"))
    assert "can't see a CUDA GPU" in msg
    assert "Lower Workers" in run.friendly_error(OSError("[WinError 1455] The paging file is too small"))
    assert run.friendly_error(KeyError("names")) == "KeyError: 'names'"


def test_export_missing_weights_reports_error(tmp_path):
    exp = tmp_path / "export.json"
    exp.write_text(json.dumps({"half": False}), encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "weightmaker.train.run", "--export",
                        str(tmp_path / "nope.pt"), str(exp), "640"],
                       capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1], timeout=120)
    assert r.returncode == 1
    events = [l for l in r.stdout.splitlines() if l.startswith("@@error ")]
    assert events and "not found" in json.loads(events[0][8:])["message"]


def test_config_loading_ignores_unknown_and_missing_keys():
    import json

    from weightmaker.augment.pipeline import AugmentConfig
    from weightmaker.train.config import ExportConfig, TrainConfig

    # A file from a newer version (extra keys) or an older one (missing keys) still loads.
    d = json.loads(TrainConfig(epochs=7).to_json())
    d["future_option"] = 1
    d["export"]["future_export_option"] = True
    del d["patience"]
    cfg = TrainConfig.from_json(json.dumps(d))
    assert cfg.epochs == 7 and cfg.patience == TrainConfig().patience
    assert isinstance(cfg.export, ExportConfig)
    assert TrainConfig.from_json('{"export": null}').export == ExportConfig()

    a = json.loads(AugmentConfig(copies_per_image=5).to_json())
    a["new_global"] = 3
    a["ops"]["rotate"] = {"enabled": True, "new_op_knob": 1}  # no prob/strength saved
    a["ops"]["op_from_the_future"] = {"enabled": True}
    loaded = AugmentConfig.from_json(json.dumps(a))
    assert loaded.copies_per_image == 5
    assert loaded.ops["rotate"].enabled is True
    assert loaded.ops["rotate"].strength == AugmentConfig().ops["rotate"].strength
    assert "op_from_the_future" not in loaded.ops
