# WeightMaker

A Windows 11 desktop app for building your own YOLO datasets from video:

The five steps live in the sidebar (Ctrl+1 to Ctrl+5 jump between them):

1. **Import Video**: download a video you own or have permission to use (YouTube or any site yt-dlp supports), or pick a local file, and extract frames into a project folder with the name you choose.
2. **Annotate**: label frames for detection (boxes), segmentation (polygons) or pose (keypoints), with model-assisted pre-labeling.
3. **Dataset**: split into train/val and write an Ultralytics `data.yaml`.
4. **Augment** and **Train & export ONNX**: see [docs/augment-and-train.md](docs/augment-and-train.md) (these pages appear once that part of the app is installed).

The app follows the Windows light/dark setting; pick Light or Dark yourself under **Appearance** at the bottom of the sidebar (or View → Appearance). Press F1 for every keyboard shortcut.

Built and tuned for an NVIDIA RTX 50-series GPU (CUDA 12.8+ PyTorch builds), but it runs on any Windows 11 PC.

## Install

1. Install Python 3.12 from python.org (tick "Add python.exe to PATH").
2. Download this repository and double-click `setup.bat`. It asks before downloading anything.
3. Start the app with `run.bat` (or `python -m weightmaker`).

The app asks in a pop-up before every further download: yt-dlp, Deno and imageio-ffmpeg (needed for YouTube), PyTorch with CUDA, Ultralytics, the CLIP text encoder and model weights. Model weights are kept in `%LOCALAPPDATA%\WeightMaker\models`.

## If something goes wrong

Unexpected errors show a short message and are saved, with full details, to `%LOCALAPPDATA%\WeightMaker\logs\errors.log` (a hard crash leaves `crash.log` there). **Help → Show error logs** opens that folder; attach those files when reporting a problem.

## Updates

WeightMaker checks GitHub for a newer release a few seconds after it starts and every 6 hours while it's open. When there is one it asks first; nothing is downloaded until you click **Download and install**. After the download you choose **Restart now** or **When I close WeightMaker**, and the app swaps its files, installs any new Python packages, and (if you chose restart) reopens.

* Kept: `.venv`, your projects, settings and model weights. The previous app files are kept in `.update_backup\` until the next update, and any error rolls the update back.
* **Help → Check for updates…** checks right away; **Help → Check for updates automatically** turns the background check off.
* "Skip this version" stops the reminder for that release only.
* A log of each update is written to `%LOCALAPPDATA%\WeightMaker\update.log`.

Publishing an update: see [docs/releasing.md](docs/releasing.md).

## Project folder layout

```
<Documents>\WeightMaker\<your project name>\
    project.json        task, classes, keypoint names
    source\             downloaded video
    images\all\         extracted frames
    labels\all\         YOLO labels (one .txt per frame; empty file = frame has no objects)
    dataset\            built by the Dataset page: images/{train,val}, labels/{train,val}, data.yaml
```

## Frame extraction

* Save one frame every N seconds, optionally between a start and stop time, up to a maximum count.
* **Skip near-duplicates**: drops frames that look almost the same as the last saved frame, so static scenes don't flood the dataset.
* **Skip blurry frames**: drops motion-blurred frames (Laplacian variance threshold; try 50–150).
* Optional downscale and JPEG/PNG output.

## Annotation

| Key | Action |
| --- | --- |
| V / B / P / K / S | Select, Box, Polygon, Pose, Smart segment |
| A / D | Previous / next frame (labels save automatically) |
| 1–9 | Pick class (also re-classes the selected shape) |
| C | Copy labels from the previous frame (fast for video) |
| E | Mark frame empty (a background example) |
| Ctrl+L | Auto-label with a model |
| Ctrl+Z / Ctrl+Y | Undo / redo |
| Delete, Esc, F | Delete shape, cancel, fit image |
| Wheel, middle-drag or Space+drag | Zoom, pan |

* **Polygons**: click points, then click the first point or press Enter. With Select, double-click an edge to add a point and right-click a point to remove it.
* **Pose**: drag the box, then click keypoints in order. Shift+click marks a keypoint occluded, right-click or N skips one that isn't visible. Keypoint names, skeleton lines and left/right flip pairs are set with **Edit keypoints…** (COCO 17-point body preset included); flip pairs are guessed from left/right names and written to `data.yaml` as `flip_idx`.
* **Smart segment (SAM 2.1)**: left-click the object, right-click background to exclude, or drag a box; Enter keeps the polygon.
* **Auto-label**: pre-label one frame or every unlabeled frame with
  * YOLOE-26 open-vocabulary models, which look for *your* class names (e.g. "red car"),
  * YOLO26 / YOLO11 COCO detection, segmentation or pose models,
  * or your own trained `.pt` model.
  Always review pre-labels; a model's mistakes become training mistakes.
* Any shape works under any task: polygons export as boxes for detection, boxes as rectangles for segmentation.

## Dataset split

Frames from one video are nearly identical neighbours, so a random split would leak them into validation and inflate scores. The Dataset page keeps runs of consecutive frames (default 10) on the same side of the split. Frames you haven't reviewed are left out; frames marked empty are kept as background examples.

## Development

```
pip install -r requirements.txt pytest
python -m pytest tests
```

Notes:
* YouTube support in yt-dlp needs the `yt-dlp-ejs` package and a JavaScript runtime since late 2025. The app installs `yt-dlp[default]`, `deno` and `imageio-ffmpeg` from pip after asking.
* YouTube only offers H.264 up to 1080p. 1440p, 4K and most 60 fps streams are VP9 or AV1, so the downloader picks the highest resolution and frame rate first (preferring SDR and VP9 when there is a choice). If OpenCV can't decode the file, frames are read through ffmpeg instead (using the NVIDIA decoder when available).
* OpenCV on Windows can't open paths with non-English characters, so downloads are saved under the video id.
