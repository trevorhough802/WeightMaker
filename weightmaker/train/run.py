"""Training worker, run as ``python -m weightmaker.train.run <config.json>``.

Runs in its own process so the window stays responsive, Stop can kill it
cleanly, and Windows dataloader workers (which re-import __main__) are safe.
Lines starting with ``@@`` are machine-readable events for the GUI; all other
output is Ultralytics' normal log.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from .config import ExportConfig, TrainConfig
from .models import weight_name


def emit(kind: str, **data) -> None:
    print(f"@@{kind} " + json.dumps(data, default=str), flush=True)


def _scalar(v):
    try:
        return round(float(v), 5)
    except (TypeError, ValueError):
        return None


def export_onnx(weights: str | Path, imgsz: int, exp: ExportConfig, device: str = "0") -> Path:
    from ultralytics import YOLO

    nms = {"raw": None, "end2end": False, "nms": True}[exp.output]
    model = YOLO(str(weights))
    out = model.export(
        format="onnx", imgsz=imgsz, opset=exp.opset, simplify=exp.simplify,
        dynamic=exp.dynamic, half=exp.half and device != "cpu", nms=nms,
        device=device if exp.half else "cpu",
    )
    return Path(out)


def describe_onnx(path: Path) -> dict:
    """Input/output names and shapes, so the user knows what the file expects."""
    info: dict = {"path": str(path), "size_mb": round(path.stat().st_size / 2**20, 1)}
    try:
        import onnx

        m = onnx.load(str(path), load_external_data=False)

        def shapes(vals):
            return {v.name: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim] for v in vals}

        info["inputs"] = shapes(m.graph.input)
        info["outputs"] = shapes(m.graph.output)
        info["opset"] = max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))
        info["metadata"] = {p.key: p.value for p in m.metadata_props if p.key in ("names", "imgsz", "task", "end2end")}
    except Exception as exc:  # noqa: BLE001
        info["error"] = str(exc)
    return info


def main(cfg_path: str) -> int:
    cfg = TrainConfig.from_json(Path(cfg_path).read_text(encoding="utf-8"))
    from ultralytics import YOLO

    if cfg.resume_from:
        model = YOLO(cfg.resume_from)
        emit("status", message=f"Resuming {cfg.resume_from}")
    else:
        src = weight_name(cfg.family, cfg.size, cfg.task, cfg.pretrained)
        # The worker runs inside the weights cache folder, so a base model
        # downloaded once (after the GUI asked) is found there next time.
        model = YOLO(src)
        emit("status", message=f"Loaded base model {src}")

    def on_epoch_end(trainer):
        metrics = {k: _scalar(v) for k, v in (trainer.metrics or {}).items()}
        loss = trainer.label_loss_items(trainer.tloss, prefix="train") if trainer.tloss is not None else {}
        emit("epoch", epoch=min(trainer.epoch + 1, trainer.epochs), epochs=trainer.epochs,
             metrics=metrics, loss={k: _scalar(v) for k, v in loss.items()},
             fitness=_scalar(trainer.fitness), best_fitness=_scalar(trainer.best_fitness),
             save_dir=str(trainer.save_dir))

    def on_batch_end(trainer):
        # throttled progress within an epoch
        now = time.monotonic()
        if now - getattr(on_batch_end, "t", 0) > 1.0:
            on_batch_end.t = now
            emit("batch", epoch=trainer.epoch + 1, epochs=trainer.epochs)

    model.add_callback("on_fit_epoch_end", on_epoch_end)
    model.add_callback("on_train_batch_end", on_batch_end)

    if cfg.resume_from:
        model.train(resume=True)
    else:
        model.train(**cfg.ultralytics_args())

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    emit("trained", save_dir=str(save_dir), best=str(best))

    if cfg.export.enabled and best.exists():
        emit("status", message="Exporting ONNX")
        onnx_path = export_onnx(best, cfg.imgsz, cfg.export, cfg.device)
        emit("exported", **describe_onnx(onnx_path))
    emit("done", save_dir=str(save_dir))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python -m weightmaker.train.run <config.json>")
        sys.exit(2)
    if sys.argv[1] == "--export":
        # python -m weightmaker.train.run --export <weights.pt> <export.json> <imgsz>
        exp = ExportConfig(**json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")))
        p = export_onnx(sys.argv[2], int(sys.argv[4]), exp, "0" if exp.half else "cpu")
        emit("exported", **describe_onnx(p))
        sys.exit(0)
    try:
        sys.exit(main(sys.argv[1]))
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        emit("error", message=f"{type(exc).__name__}: {exc}")
        sys.exit(1)
