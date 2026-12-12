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


def _lut(fn) -> np.ndarray:
    """256-entry uint8 lookup table from a float function of 0..255."""
    return np.clip(fn(np.arange(256, dtype=np.float32)), 0, 255).astype(np.uint8)


def _lut3(fns) -> np.ndarray:
    """Per-channel (B, G, R) lookup table for cv2.LUT."""
    return np.stack([_lut(f) for f in fns], 1)[:, None, :]


def _blend(img, weight, colour):
    """img * (1 - weight) + colour * weight, in native code. ``weight`` is (h, w) float32 0..1."""
    h, w = img.shape[:2]
    weight = np.ascontiguousarray(weight, dtype=np.float32)
    const = np.empty_like(img)
    const[:] = colour
    return cv2.blendLinear(img, const, 1.0 - weight, weight)


def _add_noise(img, rng, sigma: float):
    """Add Gaussian noise (std ``sigma`` in 0..255 units) without float copies of the image.

    OpenCV's generator is about 3x faster than NumPy's here. It is per thread,
    and we seed it from ``rng`` so a fixed seed still gives the same output.
    """
    cv2.setRNGSeed(int(rng.integers(2**31)))
    n = np.empty(img.shape, np.int16)
    cv2.randn(n, 0, sigma)
    return cv2.add(img, n, dtype=cv2.CV_8U)


def tint(img, instances, rng, strength, ctx):
    """Colour cast: random per-channel gain, up to +-25%."""
    gains = 1 + rng.uniform(-0.25, 0.25, 3) * strength
    return cv2.LUT(img, _lut3([lambda v, g=g: v * g for g in gains])), instances


def brightness_contrast(img, instances, rng, strength, ctx):
    alpha = 1 + rng.uniform(-0.4, 0.4) * strength        # contrast
    beta = rng.uniform(-50, 50) * strength                # brightness
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta), instances


def hue_saturation(img, instances, rng, strength, ctx):
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    shift = rng.uniform(-12, 12) * strength
    gain = 1 + rng.uniform(-0.5, 0.5) * strength
    h = cv2.LUT(h, _lut(lambda x: (x + shift) % 180))
    s = cv2.LUT(s, _lut(lambda x: x * gain))
    return cv2.cvtColor(cv2.merge((h, s, v)), cv2.COLOR_HSV2BGR), instances


def noise(img, instances, rng, strength, ctx):
    sigma = rng.uniform(0.3, 1) * strength * 20
    return _add_noise(img, rng, sigma), instances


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
    if n:
        p1 = np.stack([xs, ys], 1)
        p2 = np.stack([(xs + slant * length).astype(np.int64), ys + length], 1)
        cv2.polylines(layer, np.stack([p1, p2], 1).astype(np.int32), False, 200, 1)
    layer = cv2.blur(layer, (3, 3)).astype(np.float32) * (0.6 / 255)
    dim = cv2.convertScaleAbs(img, alpha=1 - 0.25 * strength)   # rainy days are darker
    return _blend(dim, layer, 200), instances


def snow(img, instances, rng, strength, ctx):
    h, w = img.shape[:2]
    layer = np.zeros((h, w), np.float32)
    n = int(w * h / 900 * strength)
    for x, y, r in zip(rng.integers(0, w, n).tolist(), rng.integers(0, h, n).tolist(),
                       rng.integers(1, 4, n).tolist()):
        cv2.circle(layer, (x, y), r, 1.0, -1)
    layer = np.clip(cv2.GaussianBlur(layer, (5, 5), 0), 0, 1)
    washed = cv2.convertScaleAbs(img, alpha=1 - 0.15 * strength, beta=40 * strength)
    return _blend(washed, layer, 245), instances


def fog(img, instances, rng, strength, ctx):
    h, w = img.shape[:2]
    # low-frequency noise so fog is patchy, not a flat grey veil
    small = rng.uniform(0, 1, (max(2, h // 64), max(2, w // 64))).astype(np.float32)
    small = np.clip((0.25 + 0.5 * small) * strength, 0, 0.85)
    alpha = np.clip(cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC), 0, 0.85)
    return _blend(img, alpha, 220), instances


def night(img, instances, rng, strength, ctx):
    """Low light: darker, gamma, bluish, sensor noise."""
    g, k = 1 + 1.2 * strength, (1 - 0.5 * strength) * 255
    gains = (1 + 0.25 * strength, 1.0, 1 - 0.15 * strength)  # BGR: more blue
    out = cv2.LUT(img, _lut3([lambda v, c=c: (v / 255) ** g * k * c for c in gains]))
    return _add_noise(out, rng, 0.02 * strength * 255), instances


def sun_glare(img, instances, rng, strength, ctx):
    h, w = img.shape[:2]
    cx, cy = rng.uniform(0, w), rng.uniform(0, h * 0.6)
    # The glow is smooth, so compute it on a coarse grid and upscale.
    f = max(1, max(h, w) // 256)
    sh, sw = -(-h // f), -(-w // f)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32) * f
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(h, w)
    glow = np.exp(-(d / (0.25 + 0.2 * strength)) ** 2) * (strength * 0.8)
    glow = cv2.resize(glow.astype(np.float32), (sw * f, sh * f), interpolation=cv2.INTER_LINEAR)[:h, :w]
    return _blend(img, glow, (200, 235, 255)), instances


def shadow(img, instances, rng, strength, ctx):
    """Darken a random polygon, like a building or tree shadow."""
    h, w = img.shape[:2]
    pts = np.stack([rng.uniform(0, w, 5), rng.uniform(0, h, 5)], 1).astype(np.int32)
    # The edge is soft, so draw and blur at quarter size, then upscale.
    f = 4 if min(h, w) >= 64 else 1
    sh, sw = -(-h // f), -(-w // f)
    mask = np.zeros((sh, sw), np.float32)
    cv2.fillPoly(mask, [cv2.convexHull(pts // f)], 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), (max(w, h) * 0.01 + 1) / f)
    mask = cv2.resize(mask, (sw * f, sh * f), interpolation=cv2.INTER_LINEAR)[:h, :w]
    return _blend(img, mask * (0.55 * strength), 0), instances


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
