"""Extract visible external nasal contours from local images and sparse face landmarks."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image, ImageOps
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class Outline:
    view: int
    side: int
    points: np.ndarray
    regions: list[str]
    confidence: float


def read_photo(path: Path, size):
    with Image.open(path) as file:
        exif = file.getexif()
        tags = {**dict(exif), **exif.get_ifd(34665)}
        values = {}
        for tag, value in tags.items():
            key = ExifTags.TAGS.get(tag)
            if key in {"Make", "Model", "LensModel", "FocalLength", "FocalLengthIn35mmFilm", "SubjectDistance",
                       "DigitalZoomRatio", "Orientation", "ExifImageWidth", "ExifImageHeight"}:
                values[key] = float(value) if hasattr(value, "denominator") else value
        values["encoded_size"] = list(file.size)
        oriented = ImageOps.exif_transpose(file).convert("RGB")
        values["oriented_size"] = list(oriented.size)
        values["calibration_size"] = list(size)
        return np.asarray(oriented.resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255, values


def eye_span(points):
    return max(np.linalg.norm(points[33] - points[263]), .075)


def ridge_regions(y, points):
    a, b, c = points[[197, 5, 4], 1]
    return ["bridge" if p < a else "dorsum" if p < (b + c) / 2 else "tip" if p <= c + (c - b) * .80
            else "alar_base_contour" for p in y]


def exterior_path(rgb, landmarks, view, *, backdrop=None):
    """Trace a supported skin-to-background step across the nasal envelope.

    Frontal internal alar transitions and nostril shading are not external contours.
    A failed edge quality gate yields no contour for that image.
    """
    if view == 0:
        return None, "frontal view has no isolated external nasal contour"
    height, width = rgb.shape[:2]
    pts = np.asarray(landmarks) * [width, height]
    scale = eye_span(pts)
    side = int(np.sign(pts[4, 0] - pts[168, 0]))
    if side == 0 or abs(pts[4, 0] - pts[168, 0]) < .09 * scale:
        return None, "nasal projection angle insufficient"
    upper = pts[168, 1] + .10 * (pts[4, 1] - pts[168, 1])
    lower = pts[4, 1] + .79 * max(0, pts[2, 1] - pts[4, 1])
    if lower <= upper + 10:
        return None, "nasal crop too small"
    rows = np.unique(np.linspace(upper, lower, 34).round().astype(int))
    rows = rows[(rows > 1) & (rows < height - 2)]
    anchors = pts[[168, 197, 195, 5, 4, 2]]
    anchors = anchors[np.argsort(anchors[:, 1])]
    expected = np.interp(rows, anchors[:, 1], anchors[:, 0])
    stride = max(3, min(12, round(.022 * scale)))
    step = max(1, round(scale / 220))
    start = max(3 * stride, int(expected.min() - .33 * scale))
    stop = min(width - 3 * stride, int(expected.max() + .33 * scale))
    columns = np.arange(start, stop, step)
    if len(rows) < 12 or len(columns) < 12:
        return None, "nasal crop outside frame"
    smoothed = gaussian_filter(rgb, (1, 1, 0))
    inward = [smoothed[rows[:, None], columns - side * d] for d in (stride, 2 * stride)]
    outward = [smoothed[rows[:, None], columns + side * d] for d in (stride, 2 * stride, 3 * stride)]
    luma = np.array([.21, .72, .07])
    if backdrop is not None:
        exterior = np.maximum.reduce([np.linalg.norm(sample - backdrop, axis=-1) for sample in outward])
        interior = np.minimum.reduce([np.linalg.norm(sample - backdrop, axis=-1) for sample in inward])
        valid = (exterior < .029) & (interior > .075)
    else:
        bg = outward[0]
        fg = inward[0]
        chroma = lambda p: p[..., :2] / p.sum(axis=-1, keepdims=True).clip(.10)
        # Nearby cheek and nasal samples provide local pigment references despite exposure differences.
        swatch = np.rint(pts[[5, 4, 50, 280, 205, 425]]).astype(int)
        skin = smoothed[swatch[:, 1].clip(0, height - 1), swatch[:, 0].clip(0, width - 1)]
        reference = np.median(chroma(skin), axis=0)
        fg_skin = np.maximum.reduce([np.linalg.norm(chroma(p) - reference, axis=-1) for p in inward])
        bg_skin = np.minimum.reduce([np.linalg.norm(chroma(p) - reference, axis=-1) for p in outward])
        bg_stable = np.max(np.stack([np.linalg.norm(bg - p, axis=-1) for p in outward[1:]]), axis=0)
        foreground_warm = fg[..., 0] - fg[..., 2]
        background_warm = bg[..., 0] - bg[..., 2]
        valid = ((fg_skin < .105) & (foreground_warm > .07) & ((fg @ luma) > .24)
                 & ((bg_skin > .045) | (background_warm < foreground_warm * .64))
                 & (bg_stable < .22))
    a = smoothed[rows[:, None], columns - side * 2]
    b = smoothed[rows[:, None], columns + side * 2]
    edge = np.linalg.norm(a - b, axis=-1)
    cross = np.linalg.norm(inward[0] - outward[0], axis=-1)
    # A stable exterior edge needs both a local gradient and a wider step across its two sides.
    proximity = (columns[None, :] - expected[:, None]) * side / scale
    valid &= (edge > .035) & (cross > .095) & (proximity > -.065) & (proximity < .19)
    evidence = (2.4 * edge + cross - 1.6 * np.abs(proximity - .065)) * valid
    # A short gap may occur where the background has a similar colour. Continuity discourages jumps to hair.
    cost = np.where(valid, evidence, -.48 - 1.5 * np.abs(proximity - .06))
    jumps = np.abs(columns[None, :] - columns[:, None])
    previous = cost[0].copy()
    track = []
    for i in range(1, len(rows)):
        dy = rows[i] - rows[i-1]
        transition = previous[:, None] - .022 * jumps - .10 * np.maximum(jumps - 1.6 * dy, 0)
        best = transition.argmax(axis=0)
        previous = cost[i] + transition[best, np.arange(len(columns))]
        track.append(best)
    route = [int(previous.argmax())]
    for back in reversed(track):
        route.append(int(back[route[-1]]))
    route.reverse()
    indices = np.arange(len(rows))
    reliable = valid[indices, route]
    if reliable.sum() < max(9, .34 * len(rows)):
        return None, f"insufficient connected exterior evidence ({reliable.sum()}/{len(rows)})"
    # Keep the longest supported run, allowing one missing scan row without bridging separate contours.
    good = np.flatnonzero(reliable)
    longest = max(np.split(good, np.where(np.diff(good) > 3)[0] + 1), key=len)
    if len(longest) < 8 or rows[longest[-1]] - rows[longest[0]] < .13 * scale:
        return None, "exterior edge support is too short"
    near_tip = np.argmin(np.abs(rows[longest] - pts[4, 1]))
    if abs(rows[longest[near_tip]] - pts[4, 1]) > .11 * scale:
        return None, "exterior evidence does not reach the tip"
    xs = columns[np.asarray(route)[longest]]
    ys = rows[longest]
    points = np.column_stack((xs, ys)).astype(float)
    return Outline(view, side, points, ridge_regions(ys, pts), float(np.mean(evidence[longest, np.asarray(route)[longest]]))), "accepted"
