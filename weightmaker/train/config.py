"""Settings for one training run, saved as JSON next to the results."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields


def known_fields(cls, d: dict) -> dict:
    """Keep only the keys ``cls`` accepts, so a settings file written by a newer
    or older WeightMaker (extra or renamed fields) still loads instead of
    raising TypeError. Missing keys fall back to the dataclass defaults."""
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in (d or {}).items() if k in names}


@dataclass
class ExportConfig:
    enabled: bool = True
    opset: int = 17          # GUESS: widely supported by ONNX Runtime and DirectML builds
    simplify: bool = True
    dynamic: bool = False    # fixed input size is what most real-time consumers expect
    half: bool = False       # FP16 weights; needs a GPU at export time
    # "raw": classic (1, 4+nc, anchors) tensor, caller runs NMS (YOLOv8/11 layout)
    # "end2end": YOLO26 NMS-free (1, 1000, 6) rows of x1 y1 x2 y2 score class (pose: +K*3, seg: +32 mask coeffs)
    # "nms": NMS baked into the graph
    output: str = "raw"

    @classmethod
    def from_dict(cls, d: dict) -> "ExportConfig":
        return cls(**known_fields(cls, d))


@dataclass
class TrainConfig:
    data: str = ""                 # path to data.yaml
    task: str = "detect"
    family: str = "YOLO26"
    size: str = "m"
    pretrained: bool = True
    imgsz: int = 640
    epochs: int = 100
    patience: int = 30
    batch: int = -1                # -1 = auto (fills ~60% of VRAM)
    workers: int = 8               # 14900K has 32 threads; Windows dataloaders get slow past ~8-12
    device: str = "0"              # "0" first GPU, "cpu"
    cache: str = "ram"             # "", "ram", "disk"; 64 GB RAM fits most datasets
    amp: bool = True
    optimizer: str = "auto"
    lr0: float = 0.01
    seed: int = 0
    project: str = ""              # output folder; default <dataset>/runs
    name: str = ""
    resume_from: str = ""          # path to last.pt to resume
    # Ultralytics' own on-the-fly augmentation, applied each epoch on top of
    # any offline copies made in the Augment tab.
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    degrees: float = 0.0
    translate: float = 0.1
    scale: float = 0.5
    fliplr: float = 0.5
    mosaic: float = 1.0
    mixup: float = 0.0
    close_mosaic: int = 10
    export: ExportConfig = field(default_factory=ExportConfig)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "TrainConfig":
        d = json.loads(text)
        exp = ExportConfig.from_dict(d.pop("export", None) or {})
        return cls(export=exp, **known_fields(cls, d))

    def ultralytics_args(self) -> dict:
        args = dict(
            data=self.data, imgsz=self.imgsz, epochs=self.epochs, patience=self.patience,
            batch=self.batch, workers=self.workers, device=self.device,
            cache=self.cache or False, amp=self.amp, optimizer=self.optimizer, lr0=self.lr0,
            seed=self.seed, hsv_h=self.hsv_h, hsv_s=self.hsv_s, hsv_v=self.hsv_v,
            degrees=self.degrees, translate=self.translate, scale=self.scale,
            fliplr=self.fliplr, mosaic=self.mosaic, mixup=self.mixup,
            close_mosaic=self.close_mosaic, plots=True, exist_ok=False,
        )
        if self.project:
            args["project"] = self.project
        if self.name:
            args["name"] = self.name
        return args
