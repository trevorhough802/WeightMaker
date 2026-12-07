"""Image augmentations that keep YOLO labels (boxes, polygons, keypoints) right.

Every op has the signature ``op(img, instances, rng, strength, ctx)`` and
returns ``(img, instances)``. ``strength`` is 0..1 from the UI slider and is
mapped to a sensible range inside each op. Images are BGR uint8 (OpenCV).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .labels import Instance

PAD_VALUE = (114, 114, 114)  # same grey Ultralytics uses for empty borders


@dataclass
class OpContext:
    flip_idx: list[int] | None = None
    task: str = "detect"


# ------------------------------------------------------------------ geometry

def _affine_instances(instances: list[Instance], M: np.ndarray, w: int, h: int) -> list[Instance]:
    out: list[Instance] = []
    for inst in instances:
        new = copy.deepcopy(inst)
        old_area = max((inst.box[2] - inst.box[0]) * (inst.box[3] - inst.box[1]), 1e-6)
        if inst.polygon is not None:
            pts = cv2.transform(inst.polygon[None].astype(np.float64), M)[0]
            pts[:, 0] = pts[:, 0].clip(0, w)
            pts[:, 1] = pts[:, 1].clip(0, h)
            new.polygon = pts
            box = np.array([*pts.min(0), *pts.max(0)])
            ref_area = old_area * abs(np.linalg.det(M[:, :2]))
        else:
            x1, y1, x2, y2 = inst.box
            corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
            pts = cv2.transform(corners[None], M)[0]
            box = np.array([*pts.min(0), *pts.max(0)])
            ref_area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-6)
            if inst.keypoints is None:
                # Rotating a box's corners overstates its size. Shrink towards
                # the centre the same way albumentations' "ellipse" method does.
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                ang = np.arctan2(M[1, 0], M[0, 0])
                s = np.hypot(M[0, 0], M[1, 0])
                bw, bh = (x2 - x1) * s, (y2 - y1) * s
                c, sn = abs(np.cos(ang)), abs(np.sin(ang))
                # ellipse inscribed in the box, rotated: tighter than corners
                ew = np.sqrt((bw / 2 * c) ** 2 + (bh / 2 * sn) ** 2) * 2
                eh = np.sqrt((bw / 2 * sn) ** 2 + (bh / 2 * c) ** 2) * 2
                ew, eh = (ew + (box[2] - box[0])) / 2, (eh + (box[3] - box[1])) / 2
                box = np.array([cx - ew / 2, cy - eh / 2, cx + ew / 2, cy + eh / 2])
                ref_area = ew * eh
        box[[0, 2]] = box[[0, 2]].clip(0, w)
        box[[1, 3]] = box[[1, 3]].clip(0, h)
        new.box = box
        if inst.keypoints is not None:
            kp = new.keypoints.copy()
            kp[:, :2] = cv2.transform(kp[None, :, :2].astype(np.float64), M)[0]
            outside = (kp[:, 0] < 0) | (kp[:, 0] >= w) | (kp[:, 1] < 0) | (kp[:, 1] >= h)
            kp[outside, 2] = 0
            new.keypoints = kp
        bw, bh = box[2] - box[0], box[3] - box[1]
        # drop objects pushed mostly out of frame (Ultralytics uses 10% / 2px)
        if bw > 2 and bh > 2 and (bw * bh) / ref_area > 0.1:
            out.append(new)
    return out


def _warp(img, instances, M):
    h, w = img.shape[:2]
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=PAD_VALUE)
    return img, _affine_instances(instances, M, w, h)


def rotate(img, instances, rng, strength, ctx):
    """Slight rotation, up to 15 degrees at full strength."""
    h, w = img.shape[:2]
    angle = rng.uniform(-1, 1) * 15 * strength
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return _warp(img, instances, M)


def zoom_shift(img, instances, rng, strength, ctx):
    """Scale by up to +-30% and shift by up to 10% of the frame."""
    h, w = img.shape[:2]
    s = 1 + rng.uniform(-0.3, 0.3) * strength
    tx, ty = rng.uniform(-0.1, 0.1, 2) * strength * np.array([w, h])
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, s)
    M[:, 2] += (tx, ty)
    return _warp(img, instances, M)


def hflip(img, instances, rng, strength, ctx):
    """Mirror left-right. Pose datasets need flip_idx in data.yaml."""
    has_kpts = any(i.keypoints is not None for i in instances)
    if has_kpts and not ctx.flip_idx:
        return img, instances  # can't know which keypoints swap sides
    w = img.shape[1]
    out = []
    for inst in instances:
        new = copy.deepcopy(inst)
        x1, y1, x2, y2 = inst.box
        new.box = np.array([w - x2, y1, w - x1, y2])
        if inst.polygon is not None:
            new.polygon[:, 0] = w - inst.polygon[:, 0]
        if inst.keypoints is not None:
            kp = inst.keypoints.copy()
            kp[:, 0] = np.where(kp[:, 2] > 0, w - kp[:, 0], 0)
            new.keypoints = kp[ctx.flip_idx]
        out.append(new)
    return cv2.flip(img, 1), out


# ---------------------------------------------------------------- photometric

def _odd(n: float) -> int:
    n = max(1, int(round(n)))
    return n if n % 2 else n + 1


def gaussian_blur(img, instances, rng, strength, ctx):
    k = _odd(1 + rng.uniform(0.3, 1) * strength * 10)
    return cv2.GaussianBlur(img, (k, k), 0), instances


def motion_blur(img, instances, rng, strength, ctx):
    k = max(3, _odd(3 + rng.uniform(0.3, 1) * strength * 18))
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
    kernel = cv2.warpAffine(kernel, M, (k, k))
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(img, -1, kernel), instances


def tint(img, instances, rng, strength, ctx):
    """Colour cast: random per-channel gain, up to +-25%."""
    gains = 1 + rng.uniform(-0.25, 0.25, 3) * strength
    return np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8), instances


def brightness_contrast(img, instances, rng, strength, ctx):
    alpha = 1 + rng.uniform(-0.4, 0.4) * strength        # contrast
    beta = rng.uniform(-50, 50) * strength                # brightness
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta), instances


def hue_saturation(img, instances, rng, strength, ctx):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-12, 12) * strength) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * (1 + rng.uniform(-0.5, 0.5) * strength), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR), instances


def noise(img, instances, rng, strength, ctx):
    sigma = rng.uniform(0.3, 1) * strength * 20
    n = rng.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8), instances


def jpeg(img, instances, rng, strength, ctx):
    q = int(95 - rng.uniform(0.3, 1) * strength * 70)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return (cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img), instances


def rain(img, instances, rng, strength, ctx):
    h, w = img.shape[:2]
    layer = np.zeros((h, w), np.uint8)
    n = int(w * h / 600 * strength)
    length = max(4, int(h * 0.04))
    slant = rng.uniform(-0.4, 0.4)
    xs = rng.integers(0, w, n)
    ys = rng.integers(0, h, n)
    for x, y in zip(xs, ys):
        cv2.line(layer, (int(x), int(y)), (int(x + slant * length), int(y + length)), 200, 1)
    layer = cv2.blur(layer, (3, 3)).astype(np.float32)[..., None] / 255
    dim = img.astype(np.float32) * (1 - 0.25 * strength)   # rainy days are darker
    out = dim * (1 - layer * 0.6) + 200 * layer * 0.6
    return np.clip(out, 0, 255).astype(np.uint8), instances


def snow(img, instances, rng, strength, ctx):
    h, w = img.shape[:2]
    layer = np.zeros((h, w), np.float32)
    n = int(w * h / 900 * strength)
    for x, y, r in zip(rng.integers(0, w, n), rng.integers(0, h, n), rng.integers(1, 4, n)):
        cv2.circle(layer, (int(x), int(y)), int(r), 1.0, -1)
    layer = cv2.GaussianBlur(layer, (5, 5), 0)[..., None]
    out = img.astype(np.float32) * (1 - 0.15 * strength) + 40 * strength   # washed-out
    out = out * (1 - layer) + 245 * layer
    return np.clip(out, 0, 255).astype(np.uint8), instances


def fog(img, instances, rng, strength, ctx):
    h, w = img.shape[:2]
    # low-frequency noise so fog is patchy, not a flat grey veil
    small = rng.uniform(0, 1, (max(2, h // 64), max(2, w // 64))).astype(np.float32)
    patch = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    alpha = np.clip((0.25 + 0.5 * patch) * strength, 0, 0.85)[..., None]
    out = img.astype(np.float32) * (1 - alpha) + 220 * alpha
    return np.clip(out, 0, 255).astype(np.uint8), instances


def night(img, instances, rng, strength, ctx):
    """Low light: darker, gamma, bluish, sensor noise."""
    f = img.astype(np.float32) / 255
    f = f ** (1 + 1.2 * strength) * (1 - 0.5 * strength)
    f *= np.array([1 + 0.25 * strength, 1.0, 1 - 0.15 * strength])  # BGR: more blue
    f += rng.normal(0, 0.02 * strength, f.shape)
    return np.clip(f * 255, 0, 255).astype(np.uint8), instances


def sun_glare(img, instances, rng, strength, ctx):
    h, w = img.shape[:2]
    cx, cy = rng.uniform(0, w), rng.uniform(0, h * 0.6)
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(h, w)
    glow = np.exp(-(d / (0.25 + 0.2 * strength)) ** 2)[..., None] * strength * 0.8
    out = img.astype(np.float32) * (1 - glow) + np.array([200, 235, 255]) * glow
    return np.clip(out, 0, 255).astype(np.uint8), instances


def shadow(img, instances, rng, strength, ctx):
    """Darken a random polygon, like a building or tree shadow."""
    h, w = img.shape[:2]
    pts = np.stack([rng.uniform(0, w, 5), rng.uniform(0, h, 5)], 1).astype(np.int32)
    mask = np.zeros((h, w), np.float32)
    cv2.fillPoly(mask, [cv2.convexHull(pts)], 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), max(w, h) * 0.01 + 1)[..., None]
    out = img.astype(np.float32) * (1 - mask * 0.55 * strength)
    return np.clip(out, 0, 255).astype(np.uint8), instances


Op = Callable[..., tuple]

# key -> (label, group, function, default strength)
OPS: dict[str, tuple[str, str, Op, float]] = {
    "rotate": ("Slight rotation", "Geometry", rotate, 0.5),
    "zoom_shift": ("Zoom and shift", "Geometry", zoom_shift, 0.5),
    "hflip": ("Mirror left-right", "Geometry", hflip, 1.0),
    "gaussian_blur": ("Blur", "Camera", gaussian_blur, 0.4),
    "motion_blur": ("Motion blur", "Camera", motion_blur, 0.4),
    "noise": ("Sensor noise", "Camera", noise, 0.4),
    "jpeg": ("JPEG compression", "Camera", jpeg, 0.5),
    "tint": ("Colour tint", "Colour", tint, 0.5),
    "brightness_contrast": ("Brightness and contrast", "Colour", brightness_contrast, 0.5),
    "hue_saturation": ("Hue and saturation", "Colour", hue_saturation, 0.5),
    "rain": ("Rain", "Weather", rain, 0.5),
    "snow": ("Snow", "Weather", snow, 0.5),
    "fog": ("Fog and haze", "Weather", fog, 0.5),
    "night": ("Night / low light", "Weather", night, 0.5),
    "sun_glare": ("Sun glare", "Weather", sun_glare, 0.5),
    "shadow": ("Shadows", "Weather", shadow, 0.5),
}

# Apply geometry first, then colour, then weather, then camera effects,
# which is roughly the order these things happen in the real world.
ORDER = ["rotate", "zoom_shift", "hflip", "tint", "brightness_contrast", "hue_saturation",
         "shadow", "fog", "rain", "snow", "night", "sun_glare",
         "gaussian_blur", "motion_blur", "noise", "jpeg"]
assert set(ORDER) == set(OPS)
