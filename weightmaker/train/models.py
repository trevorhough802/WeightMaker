"""Catalogue of Ultralytics YOLO bases, sizes and image sizes offered in the UI."""
from __future__ import annotations

# Display name -> weight-file prefix. YOLO26 is Ultralytics' newest family
# (NMS-free end-to-end head); YOLO11 and YOLOv8 are kept because many existing
# ONNX consumers were written for their output layout.
FAMILIES = {
    "YOLO26": "yolo26",
    "YOLO11": "yolo11",
    "YOLOv8": "yolov8",
}

SIZES = {  # UI label -> model scale letter
    "Nano (n)": "n",
    "Small (s)": "s",
    "Medium (m)": "m",
    "Large (l)": "l",
    "Extra large / heavy (x)": "x",
}

TASK_SUFFIX = {"detect": "", "segment": "-seg", "pose": "-pose"}

# Square input sizes; Ultralytics needs multiples of 32 (the max stride).
IMAGE_SIZES = [256, 320, 416, 480, 512, 640, 736, 832, 960, 1024, 1280]

# Rough VRAM-safe batch sizes for a 12 GB card (RTX 5070) at 640 px, used as
# the hint next to "Auto". Auto batch (-1) measures it properly at start.
# GUESS: estimates, not measured on a 5070.
BATCH_HINT_640 = {"n": 64, "s": 48, "m": 24, "l": 16, "x": 8}


def weight_name(family: str, size: str, task: str, pretrained: bool = True) -> str:
    """e.g. ('YOLO26', 'm', 'pose') -> 'yolo26m-pose.pt' (or .yaml for scratch)."""
    stem = f"{FAMILIES[family]}{size}{TASK_SUFFIX[task]}"
    return stem + (".pt" if pretrained else ".yaml")


def suggested_batch(size: str, imgsz: int) -> int:
    b = BATCH_HINT_640[size] * (640 / imgsz) ** 2
    return max(1, int(b // 2 * 2))
