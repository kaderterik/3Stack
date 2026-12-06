"""Calculate independent geometry and profile checks for the E0 audit."""

import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np
import torch

from backend.flame import FlameModel
from experiments.nose_45.analysis import anchor, regional_vertices
from experiments.nose_d.camera import estimate_cameras
from experiments.nose_d.correspondence import nose_crops
from experiments.pixel3dmm_nose.evaluate import centerline
from experiments.pixel3dmm_nose.refine import refine

NEW_SHAPE_GUARDS = {
    "arched": "hump_height_absolute_error",
    "crooked": "dorsum_lateral_bend",
    "asymmetric": "alae_depth_asymmetry",
    "wide": "alae_width",
    "straight": "hump_height_absolute_error",
    "upturned": "tip_minus_base_vertical",
}


def paired(cases, getter):
    arrays = {method: [float(getter(case["scores"][method]["geometry"])) for case in cases]
              for method in ("B", "E0")}
    return {method: median(values) for method, values in arrays.items()}


def held_out(case, name):
    return np.mean([row[name] for row in case["heldout"].values()])


def apex_volume(model, points):
    """Integrate the exposed tip relief over a fixed square in head coordinates."""
    baseline = anchor(model.template.numpy(), model)
    tip = baseline[model.ids == 4][0]
    axis = np.linspace(-.006, .006, 13)
    grid = np.stack(np.meshgrid(tip[0]+axis, tip[1]+axis), axis=-1)
    front = centerline(points, model.triangles, grid.reshape(-1, 2)).reshape(13, 13)
    plane = float(baseline[model.ids == 2, 2][0])
    return float(np.trapezoid(np.trapezoid(np.maximum(front-plane, 0), x=axis, axis=1), x=axis))


def surface_scope(model, points, truth):
    nodes, labels = regional_vertices(model)
    nearest = np.argmin(np.linalg.norm(
        model.template.numpy()[nodes, None] - anchor(model.template.numpy(), model)[np.isin(model.ids, [4, 2])][None],
        axis=-1), axis=1)
    groups = {label: nodes[labels == label] for label in ("bridge", "dorsum", "alae")}
    groups["tip"] = nodes[(labels == "tip") & (nearest == 0)]
    groups["base"] = nodes[(labels == "tip") & (nearest == 1)]
    return {label: float(np.sqrt(np.square(points[ids]-truth[ids]).sum(axis=1).mean()))
            for label, ids in groups.items()}


def tip_evidence(model, case):
    with np.load(case/"reference.npz", allow_pickle=False) as file:
        truth = file["neutral"]
    known = apex_volume(model, truth)
    values = {}
    for method in ("B", "E0"):
        points = np.asarray(json.loads((case/f"{method}.json").read_text())["positions"])
        apex = apex_volume(model, points)
        values[method] = {"apex_relief_integral": apex, "apex_relief_abs_error": abs(apex-known),
                          "regional_surface_rms": surface_scope(model, points, truth)}
    return {"reference_apex_relief_integral": known, **values}


def unconstrained_control(model, case):
    views = [SimpleNamespace(**row) for row in json.loads((case/"observations.json").read_text())["views"]]
    baseline = json.loads((case/"B.json").read_text())
    frames, _ = estimate_cameras(model, views, baseline)
    crops = nose_crops(model, views, frames)
    _, audit = refine(model, views, baseline, frames, [], crops, [], [], "control")
    return {"case": case.name, "accepted_contours": audit["accepted_contour_views"],
            "moved": audit["adopted_on_fit_checks"], "max_displacement": audit["max_displacement"]}


def review(folder, model_path):
    folders = sorted(path.parent for path in folder.glob("*/results.json"))
    synth = [path for path in folders if not path.name.startswith("real-")]
    real = [path for path in folders if path.name.startswith("real-")]
    if len(synth) != 12 or len(real) != 2:
        raise ValueError("Expected 12 held-out fixtures and two existing real sets")
    model = FlameModel.load(model_path)
    cases = {p.name: json.loads((p/"results.json").read_text()) for p in folders}
    metrics = list(cases[p.name] for p in synth)
    aggregate = {
        key: paired(metrics, lambda g: g[key]) for key in
        ("nasal_vertex_rms", "dorsum_shape_rms_after_chord", "hump_height_absolute_error")
    }
    for key in ("reprojection_px", "contour_model_units"):
        aggregate[f"heldout_{key}"] = paired(metrics, lambda g: held_out(g, key))
    for region in ("bridge", "dorsum", "tip", "base", "alae"):
        aggregate[f"anchor_{region}"] = paired(metrics, lambda g: g["regional_anchor_3d_rms"][region])
    aggregate["tip_projection"] = paired(metrics, lambda g: abs(g["tip_projection_signed_error"]))
    details = {p.name: tip_evidence(model, p) for p in synth}
    for region in ("tip", "base", "alae"):
        aggregate[f"surface_{region}"] = {
            m: median(row[m]["regional_surface_rms"][region] for row in details.values()) for m in ("B", "E0")
        }
    aggregate["apex_relief_abs_error"] = {
        m: median(row[m]["apex_relief_abs_error"] for row in details.values()) for m in ("B", "E0")
    }

    categories = {}
    for category, key in NEW_SHAPE_GUARDS.items():
        def selected(g):
            return g[key] if key in g else g["shape_descriptors"]["abs_error"][key]
        items = [case for name, case in cases.items() if name.startswith(category+"-")]
        target = paired(items, selected)
        ridge = paired(items, lambda g: g["dorsum_shape_rms_after_chord"])
        categories[category] = {"feature": key, "feature_error": target, "dorsal_shape_error": ridge}
    held_out_real = {p.name: {m: cases[p.name]["scores"][m]["manual_left"]["two_way_rms_px"]
                               for m in ("B", "B-sabit", "E0")} for p in real}
    guard_protected = ("anchor_tip","anchor_base","anchor_alae","surface_tip","surface_base","surface_alae","tip_projection")
    checks = {
        "nasal_surface_median_improved_5pct": aggregate["nasal_vertex_rms"]["E0"] <= .95*aggregate["nasal_vertex_rms"]["B"],
        "heldout_contour_improved_5pct": aggregate["heldout_contour_model_units"]["E0"] <= .95*aggregate["heldout_contour_model_units"]["B"],
        "heldout_landmarks_protected": aggregate["heldout_reprojection_px"]["E0"] <= 1.05*aggregate["heldout_reprojection_px"]["B"],
        "all_target_morphologies_protected": all(v["E0"] <= v["B"] + max(.05*v["B"],.0002)
                                               for v in (entry["feature_error"] for entry in categories.values())),
        "flat_and_crooked_ridges_protected": all(v["E0"] <= v["B"] + max(.05*v["B"],.0002)
                                               for v in (categories[group]["dorsal_shape_error"]
                                                         for group in ("straight","crooked"))),
        "tip_base_alae_protected": all(aggregate[k]["E0"] <= aggregate[k]["B"]+max(.05*aggregate[k]["B"],.0002)
                                       for k in guard_protected),
        "real_contour_after_camera_match_protected": all(v["E0"] <= 1.05*v["B-sabit"] for v in held_out_real.values()),
        "geometrically_valid": all(case["outside_support_max"] <= 1e-8 and case["unchanged_topology"]
                                  for case in cases.values()),
    }
    return {"ship_E0": all(checks.values()), "checks": checks, "median": aggregate,
            "categories": categories, "heldout_real_rms_px": held_out_real, "tip_surface_evidence": details,
            "no_contour_control": unconstrained_control(model,folder/"arched-1")}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--cases",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    report=review(args.cases,args.model)
    (args.cases.parent/"decision.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"checks":report["checks"],"medians":report["median"],"real":report["heldout_real_rms_px"]},indent=2))
