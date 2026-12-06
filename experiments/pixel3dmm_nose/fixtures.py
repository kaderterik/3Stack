"""Prepare three calibrated synthetic views per nose and optional local real triplets."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import torch

from backend.flame import FlameModel, exp_rotation, project
from experiments.nose_45.analysis import anchor
from experiments.nose_45.render import project_camera, raster
from experiments.nose_silhouette.observations import read_photo
from experiments.nose_silhouette.refine import nasal_window
from experiments.pixel3dmm.benchmark import load_synthetic, synthetic_surface_views

VARIANTS = ("arched", "asymmetric", "straight", "wide", "upturned")
VIEW_NAMES = ("front", "rightOblique", "leftOblique")
ANGLES = (0, 45, -45)
SIZE = 512
OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)


def make_offset(model, neutral, name):
    center = anchor(neutral, model)
    def point(index):
        return center[np.flatnonzero(model.ids == index)[0]]

    def bump(index, width, amount, axis):
        radial = np.exp(-.5 * np.square((neutral - point(index)) / width).sum(axis=-1))
        delta[:, axis] += radial * amount

    delta = np.zeros_like(neutral)
    if name == "arched":
        bump(195, [.008, .010, .013], .007, 2)
        bump(5, [.008, .011, .014], .003, 2)
    if name == "asymmetric":
        bump(195, [.010, .014, .014], .0045, 2)
        bump(4, [.009, .011, .014], .004, 0)
        bump(98, [.006, .007, .010], -.003, 0)
        bump(98, [.006, .007, .010], .004, 2)
    if name == "straight":
        # Move the mid-dorsum toward the chord between its upper and lower anchor.
        top, mid, bottom = (point(i) for i in (6, 195, 5))
        target = np.interp(mid[1], [bottom[1], top[1]], [bottom[2], top[2]])
        bump(195, [.010, .012, .014], float(target - mid[2]) - .0025, 2)
    if name == "wide":
        bump(98, [.009, .008, .012], np.sign(point(98)[0]) * .006, 0)
        bump(327, [.009, .008, .012], np.sign(point(327)[0]) * .006, 0)
    if name == "upturned":
        bump(4, [.012, .014, .013], .0065, 1)
        bump(4, [.012, .012, .014], .0035, 2)
        bump(2, [.008, .009, .011], .0025, 1)
    return delta * nasal_window(model.template.numpy())[:, None]


def square_box(points, size, margin):
    lower, upper = points.min(axis=0), points.max(axis=0)
    side = min(int(np.ceil(max(upper - lower) * margin)), *size)
    corner = np.minimum(np.maximum(np.rint((upper + lower - side) / 2), 0), np.asarray(size) - side).astype(int)
    return (*corner.tolist(), *np.add(corner, side).tolist())


def save_view(output, index, rgb, mask, box):
    rgb.save(output / f"source-{index}.png")
    rgb.crop(box).resize((SIZE, SIZE), Image.Resampling.BICUBIC).save(output / f"input-{index}.png")
    mask.crop(box).resize((SIZE, SIZE), Image.Resampling.NEAREST).save(output / f"mask-{index}.png")
    return list(box)


def synthetic_case(model, name, output, reference):
    base_views, neutral, rotations, shift, distance, focal = reference
    views = deepcopy(base_views)
    delta = make_offset(model, neutral, name)
    truth = neutral + delta
    points = torch.from_numpy(truth).float().expand(3, -1, -1)
    xy, depth = project(points, rotations, shift, distance, focal)
    cameras = torch.cat((xy * depth[..., None] / focal[:, None, None], depth[..., None]), dim=-1).numpy()
    boxes = []
    for index, (view, camera, angle) in enumerate(zip(views, cameras, ANGLES)):
        view.rotation = [0., float(np.sin(np.deg2rad(angle)/2)), 0., float(np.cos(np.deg2rad(angle)/2))]
        size = view.width, view.height
        pixels = project_camera(camera, float(focal[index]), size)
        keypoints = project_camera(anchor(camera, model), float(focal[index]), size) / size
        for identifier, xy in zip(model.ids, keypoints):
            view.landmarks[identifier] = xy.tolist()
        gray, z, _ = raster(camera, pixels, model.triangles, size)
        visible = np.isfinite(z)
        rgb = np.asarray(gray).copy()
        shade = rgb[..., 0][visible].astype(np.float32)[:, None]
        rgb[visible] = np.clip(shade * np.array([1.04, .87, .81]) + [14, 11, 8], 0, 255).astype(np.uint8)
        # Synthetic inputs have only anchor landmarks. Other MediaPipe slots
        # are placeholders, so they cannot define the face crop.
        row, column = np.nonzero(visible)
        above_neck = row <= keypoints[model.ids == 152, 1][0] * size[1] + 12
        head = np.column_stack((column[above_neck], row[above_neck]))
        box = square_box(head, size, 1.25)
        boxes.append(save_view(output, index, Image.fromarray(rgb), Image.fromarray(visible), box))
    np.savez_compressed(output / "truth.npz", points=truth, cameras=cameras, focal=focal.numpy(),
                        rotations=rotations.numpy(), synthetic_delta=delta)
    return views, boxes


def real_case(output, input_json, photo_folder):
    views = [SimpleNamespace(**view) for view in json.loads(input_json.read_text())["views"]]
    if len(views) != 3:
        raise ValueError("A local real triplet must have three views")
    boxes = []
    for index, (view, key) in enumerate(zip(views, VIEW_NAMES)):
        size = view.width, view.height
        pixels, _ = read_photo(photo_folder / f"{key}-original.jpeg", size)
        rgb = Image.fromarray(np.rint(pixels * 255).astype(np.uint8))
        # The landmark oval is a reproducible prior; the independent ROI tests gate occlusion later.
        mask = Image.new("L", size)
        contour = np.asarray(view.landmarks)[list(OVAL)] * size
        ImageDraw.Draw(mask).polygon([tuple(entry) for entry in contour], fill=255)
        boxes.append(save_view(output, index, rgb, mask, square_box(contour, size, 1.42)))
    return views, boxes


def run(args):
    torch.set_num_threads(2)
    model = FlameModel.load(args.model)
    views, neutral = load_synthetic(model)
    fixture = synthetic_surface_views(model, views, neutral)
    y = torch.deg2rad(torch.tensor(ANGLES, dtype=torch.float32))
    rotations = exp_rotation(torch.stack((y*0, y, y*0), dim=-1))
    shift, distance, focal = (torch.tensor(fixture[key]) for key in ("shift", "distance", "focal"))
    reference = views, neutral, rotations, shift, distance, focal
    for name in (*VARIANTS, *(f"real-{index+1}" for index in range(len(args.real)))):
        output = args.cases / name
        output.mkdir(parents=True, exist_ok=True)
        if name in VARIANTS:
            rows, boxes = synthetic_case(model, name, output, reference)
        else:
            rows, boxes = real_case(output, *map(Path, args.real[int(name.split("-")[-1])-1]))
        (output / "views.json").write_text(json.dumps({"views": [vars(view) for view in rows],
                                                       "boxes": boxes, "synthetic": name in VARIANTS}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--real", nargs=2, action="append", default=[], metavar=("OBSERVATIONS", "PHOTOS"))
    run(parser.parse_args())
