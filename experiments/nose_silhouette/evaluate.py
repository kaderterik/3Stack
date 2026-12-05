"""Run experimental method C and score A/B/C against held-out observations."""

import argparse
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
from backend.flame import FlameModel, LIPS, NOSE, fit, quaternion_to_rotation, weighted_mean
from experiments.pixel3dmm.benchmark import load_synthetic, nose_metrics, synthetic_metrics
from experiments.nose_silhouette.observations import exterior_path, eye_span, read_photo
from experiments.nose_silhouette.refine import (
    fit_silhouette, landmark_pixels, mesh_edges, nasal_window, outline_at_rows, recover_frame,
    symmetric_contour_rms,
)


def landmark_rms(model, result, views):
    frame = [(torch.tensor(x, dtype=torch.float32), torch.tensor(r, dtype=torch.float32), f, size, error)
             for x, r, f, size, error in recover_frame(model, result, views)]
    predicted = landmark_pixels(frame, torch.zeros_like(model.template), model)
    xy = torch.tensor(np.asarray([np.asarray(v.landmarks) * [v.width, v.height] for v in views]), dtype=torch.float32)
    scale = torch.tensor([eye_span(p.numpy()) for p in xy], dtype=torch.float32)
    error = ((predicted - xy[:, model.ids]) / scale[:, None, None]).square().sum(-1)
    # Historical A/B metric. Keep this common across the three methods.
    nose = np.isin(model.ids, NOSE)
    weights = torch.ones_like(error)
    weights[:, nose] = 2.6
    weights[:, np.isin(model.ids, LIPS)] = .80
    weights[0, 105:] = 1.30
    weights[1:, 105:] = 0
    weights[1:, model.ids == 152] = .45
    rotations = torch.stack([quaternion_to_rotation(torch.tensor(v.rotation)) for v in views])
    yaw = torch.atan2(rotations[:, 0, 2], rotations[:, 2, 2])
    side = model.anchor_template[:, 0][None] * yaw[:, None]
    weights *= 1 - .52 * (side / .045).clamp(0,1) * (yaw.abs()[:,None] / .96).clamp(0,1)
    per_view = weighted_mean(error, weights)
    return {"general":float(per_view.mean().sqrt()), "nose":float(error[:, nose].mean().sqrt()),
            "per_view":per_view.sqrt().tolist()}


def contour_metrics(result, views, points, edges, view, side):
    measured = torch.tensor(points, dtype=torch.float32)
    size = (views[view].width, views[view].height)
    vertices = torch.tensor(result["views"][view])[:, :2] * torch.tensor(size)
    y = torch.linspace(float(measured[:,1].min()), float(measured[:,1].max()), 141)
    # Densify independent annotation segments rather than rewarding sparse sampling.
    x = np.interp(y.numpy(), measured[:,1], measured[:,0])
    observed = torch.column_stack((torch.tensor(x,dtype=y.dtype),y))
    prediction = outline_at_rows(vertices, edges, y, side)
    rough = outline_at_rows(vertices, edges, measured[:,1], side)
    distances = torch.cdist(observed, prediction).square()
    return {"scanline_rms_px":float((rough[:,0] - measured[:,0]).square().mean().sqrt()),
            "two_way_rms_px":float(symmetric_contour_rms(observed,prediction)),
            "observation_to_mesh_px":float(distances.amin(1).mean().sqrt()),
            "mesh_to_observation_px":float(distances.amin(0).mean().sqrt()),
            "prediction":rough.tolist()}


def camera_sensitivity(views, result):
    report = []
    for view, samples, f, d in zip(views, result["views"], result["metrics"]["focal"], result["metrics"]["distance"]):
        mesh = np.asarray(samples)
        w, h = view.width, view.height
        p = mesh[:, :2] * [w,h]
        z = mesh[:,2]
        focal_px = f*w
        alternatives = []
        for multiplier in (.9,1.1):
            altered_depth = z + d*(multiplier - 1)
            shifted = (p - [w/2,h/2]) * (multiplier*z/altered_depth)[:,None] + [w/2,h/2]
            alternatives.append(float(np.max(np.linalg.norm(shifted-p,axis=1))))
        report.append({"focal_px":focal_px,"distance_model_units":d,"max_mesh_shift_px_for_10pct_focal_and_distance":alternatives})
    return report


def run(args):
    torch.set_num_threads(2)
    model = FlameModel.load(args.model)
    if args.input:
        views = [SimpleNamespace(**v) for v in json.loads(args.input.read_text())["views"]]
        truth = None
    else:
        views, truth = load_synthetic(model)
    if args.fixture:
        fixture = json.loads(args.fixture.read_text())
        views = [SimpleNamespace(**v) for v in fixture["views"]]
        truth = np.asarray(fixture["neutral"])
    reference = {key:json.loads((args.reference/f"{key}-mesh.json").read_text()) for key in ("A","B")}
    durations = []
    for _ in range(args.repeats):
        start = perf_counter()
        base = fit(model, views)
        raw = []
        meta = []
        status = []
        for index, (path, view) in enumerate(zip(args.photos, views)):
            image, metadata = read_photo(path, (view.width, view.height))
            outline, note = exterior_path(image,view.landmarks,index,backdrop=image[0,0] if truth is not None else None)
            if outline:
                raw.append(outline)
            meta.append(metadata)
            status.append(note)
        result, info = fit_silhouette(model,views,base,raw)
        durations.append(perf_counter()-start)
    reference["C"] = result
    output = args.output
    output.mkdir(parents=True,exist_ok=True)
    metrics = result["metrics"]
    exported = {**result, "metrics": {key: metrics[key] for key in ("focal", "distance")},
                "experiment": "C", "refinement": info["refinement"]}
    (output/"C-mesh.json").write_text(json.dumps(exported))
    observations = {
        "metadata":meta, "detection":status, "method":info,
        "raw":[{"view":o.view,"side":o.side,"points":o.points.tolist(),"regions":o.regions} for o in raw],
        "camera":camera_sensitivity(views,reference["B"]),
        "timing":{"samples_s":durations,"median_s":median(durations),
                  "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**(2 if platform.system()=="Darwin" else 1))},
    }
    # Manual evaluation data is read only after C has finished and the geometry is written.
    manual = json.loads(args.manual.read_text()) if args.manual else None
    outside = nasal_window(model.template.numpy()) == 0
    score = {}
    edges = torch.from_numpy(mesh_edges(model.triangles))
    common_mask = np.asarray(reference["B"]["metrics"]["quality"]["noseVisibility"])
    for method, candidate in reference.items():
        mesh = np.asarray(candidate["positions"])
        other = np.linalg.norm((mesh - np.asarray(reference["B"]["positions"]))[outside],axis=-1)
        ring = {"off_nose_rms":float(np.sqrt(np.mean(other**2))),"off_nose_max":float(other.max())}
        results = {"landmarks":landmark_rms(model,candidate,views),
                   "regional_nose":nose_metrics(candidate,views,common_mask), "change_from_b":ring}
        if truth is not None:
            results["synthetic"] = synthetic_metrics(model,mesh,truth)
        if manual is not None:
            results["manual_contour"] = contour_metrics(candidate,views,manual,edges,2,args.manual_side)
        score[method] = results
    observations["scores"] = score
    (output/"comparison.json").write_text(json.dumps(observations,indent=2)+"\n")
    print(json.dumps({key:score[key] for key in score},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=ROOT/"backend/models/flame-2023-open.npz")
    parser.add_argument("--input",type=Path)
    parser.add_argument("--fixture",type=Path,help="Separate calibrated synthetic stress case.")
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--photos",type=Path,nargs=3,required=True)
    parser.add_argument("--manual",type=Path)
    parser.add_argument("--manual-side",type=int,choices=(-1,1),default=1)
    parser.add_argument("--repeats",type=int,default=3)
    run(parser.parse_args())
