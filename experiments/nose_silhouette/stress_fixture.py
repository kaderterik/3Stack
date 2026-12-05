"""Reuse the known synthetic identity with higher yaw angles for a contour stress test."""

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.flame import FlameModel, exp_rotation, fit, project
from experiments.pixel3dmm.benchmark import load_baseline, load_synthetic, synthetic_surface_views


def build(model, baseline_path, output):
    torch.set_num_threads(2)
    views, neutral = load_synthetic(model)
    fixture = synthetic_surface_views(model, views, neutral)
    yaw = torch.deg2rad(torch.tensor([0., 55., -60.]))
    rotations = exp_rotation(torch.stack([yaw*0, yaw, yaw*0], dim=1))
    surface = torch.tensor(fixture["opened_views"])
    landmarks = (surface[:, model.anchor_vertices] * model.anchor_weights[None, :, :, None]).sum(2)
    shift, distance, focal = [torch.tensor(fixture[key]) for key in ("shift", "distance", "focal")]
    projected, depths = project(surface, rotations, shift, distance, focal)
    projected_lm, _ = project(landmarks, rotations, shift, distance, focal)
    camera_aspect = torch.tensor([v.height / v.width for v in views])
    fixture["projected_views"] = torch.stack((
        .5 + projected[..., 0], .5 - projected[..., 1] / camera_aspect[:, None], depths
    ), dim=-1).tolist()
    for i, view in enumerate(views):
        view.rotation = [0, float((yaw[i]/2).sin()), 0, float((yaw[i]/2).cos())]
        uv = projected_lm[i] * torch.tensor([1., -view.width/view.height]) + .5
        for anchor, index in enumerate(model.ids):
            view.landmarks[index] = uv[anchor].tolist()
    fixture["rotation"] = rotations.tolist()
    fixture["views"] = [vars(view) for view in views]
    output.mkdir(parents=True, exist_ok=True)
    (output / "synthetic-reference.json").write_text(json.dumps(fixture))
    for name, fitter in (("A", load_baseline(baseline_path)), ("B", fit)):
        (output / f"{name}-mesh.json").write_text(json.dumps(fitter(model, views)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT/"backend/models/flame-2023-open.npz")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(FlameModel.load(args.model), args.baseline, args.output)
