"""Benchmark the two local fitters using identical input and evaluation coordinates."""

import argparse
import importlib.util
import json
from pathlib import Path
import platform
import resource
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.flame import FlameModel, NOSE_REGIONS, exp_rotation, fit, project
from backend.test_flame import MultiViewFitTest


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("pixel3dmm_experiment_baseline", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.fit


def load_synthetic(model):
    # Use the existing integration test's input and recreate its known neutral identity.
    fixture = MultiViewFitTest()
    fixture.model = model
    views = fixture.capture()
    beta = torch.zeros(model.identity.shape[-1])
    beta[:4] = torch.tensor([1.1, -0.75, 0.8, 0.65])
    return views, model.template.numpy() + model.identity.numpy() @ beta.numpy()


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def nose_metrics(result, views, nose_mask):
    ids = np.asarray(result["sourceIndices"][:105])
    indices = np.flatnonzero(np.isin(ids, [i for group in NOSE_REGIONS.values() for i in group]))
    observed = np.asarray([v.landmarks for v in views])
    size = np.asarray([[v.width, v.height] for v in views])
    eye_width = np.maximum(np.linalg.norm((observed[:, 33] - observed[:, 263]) * size, axis=1), 0.075 * size[:, 0])
    reprojected = np.asarray(result["anchorUV"])[:, indices]
    error = np.linalg.norm((reprojected - observed[:, ids[indices]]) * size[:, None], axis=2) / eye_width[:, None]
    error = np.where(nose_mask, error, np.nan)

    def region_mse(indices):
        values = error[:, indices]
        counts = np.isfinite(values).sum(axis=1)
        return np.nansum(values ** 2, axis=1)[counts > 0] / counts[counts > 0]

    return {
        "rms": float(np.sqrt(region_mse(slice(None)).mean())),
        "per_view": [rms(row[np.isfinite(row)]) for row in error],
        "regions": {name: float(np.sqrt(region_mse(np.isin(ids[indices], group)).mean()))
                    for name, group in NOSE_REGIONS.items()},
    }


def profile_curve(vertices, triangles, heights, yaw):
    # At each horizontal plane, intersect all triangle edges and select the
    # outermost anterior silhouette in an orthographic oblique projection.
    first = vertices[triangles.reshape(-1)]
    last = vertices[np.roll(triangles, -1, axis=1).reshape(-1)]
    low, high = np.minimum(first[:, 1], last[:, 1]), np.maximum(first[:, 1], last[:, 1])
    projected = []
    angle = abs(yaw)
    for height in heights:
        usable = (height >= low) & (height <= high) & (high > low)
        a, b = first[usable], last[usable]
        t = (height - a[:, 1]) / (b[:, 1] - a[:, 1])
        section = a + t[:, None] * (b - a)
        projected.append(np.max(np.cos(angle) * np.sign(yaw) * section[:, 0] + np.sin(angle) * section[:, 2]))
    return np.array(projected)


def synthetic_metrics(model, positions, truth):
    vertices = model.anchor_vertices.numpy()
    displacement = positions - truth
    anchor_displacement = (displacement[vertices] * model.anchor_weights.numpy()[..., None]).sum(axis=1)
    nose_indices = np.isin(model.ids, [i for group in NOSE_REGIONS.values() for i in group])
    y_values = (truth[vertices, 1] * model.anchor_weights.numpy()).sum(axis=1)
    heights = np.linspace(float(y_values[model.ids == 2][0]), float(y_values[model.ids == 168][0]), 101)
    profiles = {}
    for degree in (-75, 75):
        yaw = np.deg2rad(degree)
        reference = profile_curve(truth, model.triangles, heights, yaw)
        predicted = profile_curve(positions, model.triangles, heights, yaw)
        profiles[str(degree)] = rms(predicted - reference)
    return {
        "mesh_3d_rms": rms(np.linalg.norm(displacement, axis=1)),
        "nose_3d_rms": rms(np.linalg.norm(anchor_displacement[nose_indices], axis=1)),
        "regional_3d_rms": {name: rms(np.linalg.norm(anchor_displacement[np.isin(model.ids, ids)], axis=1))
                            for name, ids in NOSE_REGIONS.items()},
        "profile_orthographic_rms": profiles,
    }


def synthetic_surface_views(model, views, truth):
    angles = torch.tensor([0.0, 0.57, -0.67])
    rotation = exp_rotation(torch.stack([angles * 0, angles, angles * 0], dim=1))
    expression = torch.tensor([[0.55, 0.15], [-0.60, 0.3], [0.4, -0.6]])
    geometry = torch.from_numpy(truth)[None] + torch.einsum("nck,vk->vnc", model.expression[:, :, :2], expression)
    shift = torch.tensor([[0.01, -0.015], [0.05, 0.02], [-0.036, -0.02]])
    focal = torch.tensor([1.19, 1.04, 1.55])
    distance = torch.tensor([0.67, 0.57, 0.86])
    xy, depth = project(geometry, rotation, shift, distance, focal)
    aspect = torch.tensor([v.height / v.width for v in views])
    uvz = torch.stack([xy[..., 0] + 0.5, 0.5 - xy[..., 1] / aspect[:, None], depth], -1)
    return {"neutral": truth.tolist(), "opened_views": geometry.tolist(), "projected_views": uvz.tolist(),
            "rotation": rotation.tolist(), "shift": shift.tolist(), "distance": distance.tolist(), "focal": focal.tolist(),
            "image_size": [[v.width, v.height] for v in views], "triangles": model.triangles.tolist()}


def main(args):
    torch.set_num_threads(2)
    model = FlameModel.load(args.model)
    if args.input:
        views = [SimpleNamespace(**v) for v in json.loads(args.input.read_text())["views"]]
        truth = None
    else:
        views, truth = load_synthetic(model)

    fitter = load_baseline(args.baseline) if args.method == "A" else fit
    durations = []
    for _ in range(args.repeats):
        start = perf_counter()
        result = fitter(model, views)
        durations.append(perf_counter() - start)
        del result
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    result = fitter(model, views)
    b = result if args.method == "B" else fit(model, views)
    quality = b["metrics"]["quality"]
    b_nose_ids = quality["noseSourceIndices"]
    ids = model.ids[np.isin(model.ids, b_nose_ids)]
    common_mask = np.asarray(quality["noseVisibility"])[:, [b_nose_ids.index(i) for i in ids]]
    metrics = {
        "timing": {"seconds": durations, "median_seconds": median(durations),
                   "process_peak_rss_mib": peak_rss / (1024 ** (2 if platform.system() == "Darwin" else 1)),
                   "gpu_used": False, "cpu_threads": torch.get_num_threads()},
        "historical_metrics": result["metrics"]["optimized"],
        "common_mask_nose": nose_metrics(result, views, common_mask),
        "synthetic": synthetic_metrics(model, np.asarray(result["positions"]), truth) if truth is not None else None,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"{args.method}-metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (args.output / f"{args.method}-mesh.json").write_text(json.dumps(result))
    if truth is not None and args.method == "B":
        (args.output / "synthetic-reference.json").write_text(json.dumps(synthetic_surface_views(model, views, truth)))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "backend/models/flame-2023-open.npz")
    parser.add_argument("--baseline", type=Path, help="Trusted copy of backend/flame.py from 3ce04ee.")
    parser.add_argument("--method", choices=("A", "B"), required=True)
    parser.add_argument("--input", type=Path, help="Local three-view MediaPipe API JSON. Omit for synthetic data.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    options = parser.parse_args()
    if options.repeats < 1 or options.method == "A" and options.baseline is None:
        parser.error("Use positive repeats and give --baseline for method A.")
    main(options)
