# Augment and Train tabs

## Augment
Point the tab at a dataset folder (or its `data.yaml`) made by the Dataset tab.
Tick effects, set each one's chance and strength, and watch the preview: boxes,
polygons and keypoints are drawn on the result, so you can see labels follow
rotations and mirroring.

Effects: slight rotation, zoom and shift, mirror left-right, colour tint,
brightness and contrast, hue and saturation, shadows, fog and haze, rain, snow,
night / low light, sun glare, blur, motion blur, sensor noise, JPEG compression.

"Create augmented copies" writes `aug_<name>_<n>.jpg` files and their labels
to a separate folder next to the dataset, `<project>/dataset_aug/`, with its own
`data.yaml`: train = original train images + copies, val = original val images.
Validation stays real footage so the scores mean something. The folder is kept
apart because the Dataset tab rebuilds `dataset/` on every split. If the dataset
is re-split later, the Train tab notices the copies are out of date and won't
use them until they are made again. "Remove augmented copies" deletes the folder.

Pose datasets need `flip_idx` in `data.yaml` for mirroring (so a left wrist
becomes a right wrist); without it mirroring is skipped.

## Train
Choose task, YOLO base (YOLO26, YOLO11, YOLOv8), size (n, s, m, l, x) and a
square image size (256 to 1280). Pretrained COCO weights are recommended.

Before anything is downloaded, one pop-up lists everything needed: the CUDA
build of PyTorch (for the RTX 5070, which needs CUDA 12.8 or newer), Python
packages, and the base model file. Nothing is fetched if you say No. Ultralytics
is run with `YOLO_AUTOINSTALL=False` so it cannot install packages by itself.

Defaults for an RTX 5070 (12 GB) with a 14900K and 64 GB RAM: auto batch size,
8 data loader workers, images cached in RAM, mixed precision on.

Training runs in a separate process. Stop kills it; "Resume a run…" with
`weights/last.pt` carries on. Results go to `<project>/runs/<name>/`. Tick "Include augmented copies" to train on them.

## ONNX export
Runs when training finishes, or on any `.pt` with "Export an existing .pt…".
The log shows the input and output shapes of the file.

| Output layout | Shape (detect, 640) | Notes |
|---|---|---|
| Raw (default) | `(1, 4 + classes, 8400)` | Classic YOLOv8/YOLO11 layout. The app using it runs NMS. Most widely supported. |
| NMS-free end-to-end | `(1, 1000, 6)` | YOLO26 only. Rows of x1 y1 x2 y2 score class. Pose adds 3 values per keypoint. |
| NMS built in | `(1, N, 6)` | NMS inside the graph. |

Input is always `images`, shape `(1, 3, size, size)`, RGB, 0..1 floats.

Run the tabs on their own: `python -m weightmaker.gui.standalone [dataset]`.
Run a training job headless: `python -m weightmaker.train.run config.json`.
