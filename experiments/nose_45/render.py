"""CPU rasterization and side-by-side reporting for the three-view geometry audit."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def vertex_normals(vertices, triangles):
    a, b, c = vertices[triangles].transpose(1, 0, 2)
    faces = np.cross(b - a, c - a)
    normals = np.zeros_like(vertices)
    for index in triangles.T:
        np.add.at(normals, index, faces)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def raster(camera, uv, triangles, size, crop=None, *, draw=True):
    """Rasterize positive camera depth with perspective-correct interpolation."""
    crop = crop if crop is not None else (0, 0, *size)
    left, top, right, bottom = crop
    width, height = right - left, bottom - top
    xy = uv - [left, top]
    depth = np.full((height, width), np.inf, dtype=np.float32)
    image = np.full((height, width), 31, dtype=np.uint8) if draw else None
    faces = np.full((height, width), -1, np.int32) if draw else None
    if draw:
        physical = camera * [1, 1, -1]
        normals = vertex_normals(physical, triangles)
        light = np.array([-.28, .54, .81])
        intensity = 104 + 117 * np.maximum(normals @ light, 0)
    for index, face in enumerate(triangles):
        pts = xy[face]
        low = np.maximum(np.floor(pts.min(axis=0)).astype(int), 0)
        high = np.minimum(np.ceil(pts.max(axis=0)).astype(int), [width - 1, height - 1])
        if (low > high).any() or (camera[face, 2] <= 0).any():
            continue
        a, b, c = pts
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(det) < 1e-8:
            continue
        xx, yy = np.meshgrid(np.arange(low[0], high[0] + 1) + .5, np.arange(low[1], high[1] + 1) + .5)
        wa = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / det
        wb = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / det
        wc = 1 - wa - wb
        inv_a, inv_b, inv_c = np.column_stack((wa.ravel(), wb.ravel(), wc.ravel())).T / camera[face, 2, None]
        projected_depth = 1 / np.maximum(inv_a + inv_b + inv_c, 1e-8)
        slices = np.s_[low[1]:high[1] + 1, low[0]:high[0] + 1]
        target = depth[slices]
        proposed = projected_depth.reshape(target.shape)
        keep = (np.minimum(np.minimum(wa, wb), wc) >= -1e-6) & (proposed < target)
        target[keep] = proposed[keep]
        if draw:
            shade = ((intensity[face] @ np.stack((inv_a, inv_b, inv_c))) * projected_depth).reshape(target.shape)
            image[slices][keep] = shade[keep].clip(0, 255).astype(np.uint8)
            faces[slices][keep] = index
    return Image.fromarray(image).convert("RGB") if draw else None, depth, faces


def project_camera(camera, focal, size):
    w, h = size
    return camera[:, :2] / camera[:, 2, None] * [focal * w, -focal * w] + [w / 2, h / 2]


def draw_points(image, points, crop, fill, radius=2):
    draw = ImageDraw.Draw(image)
    for x, y in np.asarray(points) - crop[:2]:
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=fill)


def draw_trace(image, points, crop, fill, width=2):
    coords = np.asarray(points) - crop[:2]
    if len(coords) > 1:
        ImageDraw.Draw(image).line([tuple(p) for p in coords], fill=fill, width=width)


def board(path, title, note, headers, rows, tile=(302, 290)):
    w, h = tile
    left, top, gap = 136, 113, 9
    image = Image.new("RGB", (left + (w + gap) * len(headers) + gap, top + (h + gap) * len(rows) + gap), "#101a29")
    draw = ImageDraw.Draw(image)
    font_path = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
    bold_path = font_path.with_name("Arial Bold.ttf")
    def font(size, bold=False):
        try:
            return ImageFont.truetype(str(bold_path if bold else font_path), size)
        except OSError:
            return ImageFont.load_default(size=size)
    draw.text((16, 9), title, fill="#f1f4fa", font=font(24, True))
    draw.text((16, 46), note, fill="#bdc9dc", font=font(16))
    for i, label in enumerate(headers):
        draw.text((left+i*(w+gap), 84), label, fill="#f1f4fa", font=font(17, True))
    for i, (label, images) in enumerate(rows):
        y = top + i*(h+gap)
        draw.multiline_text((15, y+h//2-19), label, fill="#f1f4fa", font=font(16, True), spacing=3)
        for j, cell in enumerate(images):
            resized = cell.copy()
            resized.thumbnail((w, h), Image.Resampling.LANCZOS)
            x = left + j*(w+gap)
            image.paste(resized, (x + (w-resized.width)//2, y + (h-resized.height)//2))
    image.save(path, quality=94)
