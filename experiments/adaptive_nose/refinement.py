"""Conservative, local, contour-supported depth refinement of a B head."""

from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
import torch

from backend.flame import NOSE
from experiments.nose_45.analysis import anchor, regional_vertices
from experiments.nose_d.camera import estimate_cameras
from experiments.nose_silhouette.observations import eye_span
from experiments.nose_silhouette.refine import (
    build_result, intersecting_pairs, landmark_pixels, mesh_edges, nasal_window,
    outline_at_rows, project_delta, select_cues, valid_mesh,
)


LOWER_LANDMARKS = (4, 2, 129, 98, 97, 326, 327, 358)
DORSAL_SPANS = {"bridge": (.67, 1.20), "dorsum": (.43, .99), "hump": (.17, .79)}
PROTECTED = {"tip": {"tip"}, "alae": {"alar_base_contour"}, "base": {"alar_base_contour"}}


@dataclass(frozen=True)
class Rules:
    minimum_confidence: float = .40
    minimum_step: float = .0018
    maximum_step: float = .0075
    maximum_camera_ratio: float = .65
    maximum_view_ratio: float = .85
    minimum_curvature_gain: float = .00105
    maximum_raw_degradation: float = .0016
    maximum_nasal_landmark_degradation: float = .006
    minimum_region_rows: int = 4
    minimum_oblique_yaw: float = 27.
    maximum_frontal_yaw: float = 15.


def geometry_support(model, points):
    """Depth bases follow B's lateral centerline and spare the lower nose."""
    template = model.template.numpy()
    landmarks = dict(zip(model.ids, anchor(template, model)))
    tip, bridge = (landmarks[i] for i in (4, 168))
    y = (template[:, 1] - tip[1]) / (bridge[1] - tip[1])
    fitted = dict(zip(model.ids, anchor(points, model)))
    midline = fitted[4][0] + y * (fitted[168][0] - fitted[4][0])
    side = np.clip(1 - ((points[:, 0] - midline) / .021) ** 2, 0, 1) ** 2
    support = nasal_window(template) * side
    excluded = model.anchor_vertices[np.isin(model.ids, LOWER_LANDMARKS)].numpy()
    candidates, names = regional_vertices(model)
    protected = np.unique(np.r_[excluded.ravel(), candidates[np.isin(names, ("tip", "alae"))]])
    distance = cKDTree(template[protected]).query(template)[0]
    buffer = np.clip(distance / .003, 0, 1)
    support *= buffer * buffer * (3 - 2 * buffer)
    support[protected] = 0
    # A smooth height gate leaves a buffer between the tip/alar surfaces and
    # the dorsal bases even when a barycentric anchor is off centre.
    low = np.clip((y - .16) / .16, 0, 1)
    support *= low * low * (3 - 2 * low)
    bases = {}
    for region, (start, end) in DORSAL_SPANS.items():
        t = np.clip((y - start) / (end - start), 0, 1)
        z = support * (4 * t * (1 - t)) ** 2
        delta = np.zeros_like(points)
        delta[:, 2] = z
        bases[region] = torch.as_tensor(delta, dtype=torch.float32)
    return bases


def torch_frames(frames):
    return [(torch.as_tensor(p, dtype=torch.float32), torch.as_tensor(r, dtype=torch.float32), f, size, error)
            for p, r, f, size, error in frames]


def contour_pixels(projected, cue, pts, edges):
    return outline_at_rows(projected[cue.view], edges, pts[:, 1], cue.side)[:, 0].numpy()


def remove_line(samples, ys):
    scale = max(float(np.ptp(ys)), 1.)
    xy = np.column_stack((np.ones(len(ys)), (ys - ys.mean()) / scale))
    coefficients = np.linalg.lstsq(xy, samples, rcond=None)[0]
    return samples - xy @ coefficients


def robust_step(response, residual):
    energy = float(response @ response)
    if energy < 1e-3:
        return 0.
    estimate = float(response @ residual / energy)
    for _ in range(2):
        weights = np.minimum(1, .012 / np.maximum(np.abs(residual - response*estimate), 1e-6))
        estimate = float((weights*response) @ residual / max((weights*response) @ response, 1e-9))
    return estimate


def contour_evidence(basis, frame_vars, selected):
    probe = .0025
    observations = []
    for frame in frame_vars:
        with torch.no_grad():
            zero = torch.zeros_like(basis)
            start, _ = project_delta(zero, frame)
            plus, _ = project_delta(basis * probe, frame)
            minus, _ = project_delta(-basis * probe, frame)
        rows = []
        for cue, pts, edges, scale, _ in selected:
            yy = pts[:, 1].numpy()
            initial = contour_pixels(start, cue, pts, edges)
            incr = contour_pixels(plus, cue, pts, edges)
            decr = contour_pixels(minus, cue, pts, edges)
            response = (incr-decr) / (2*probe*scale)
            error = (pts[:, 0].numpy() - initial) / scale
            distinct = np.abs(incr-decr) > .55
            predicted_step = robust_step(remove_line(response, yy), remove_line(error, yy))
            rows.append({"error": error, "response": response, "step": predicted_step,
                         "support_rows": int(distinct.sum()), "contour_confidence": float(cue.confidence)})
        observations.append(rows)
    return observations


def assess(evidence, rules):
    measured = np.array([[row["step"] for row in variant] for variant in evidence])
    reference = measured[0]
    center = float(np.mean(reference))
    uncertainty = float(np.max(np.abs(measured-reference[None])))
    disagreement = float(np.ptp(reference))
    visible = [item["support_rows"] for item in evidence[0]]
    confidence = min(item["contour_confidence"] for item in evidence[0])
    confidence = min(confidence / .65, 1.)
    ratio = max(abs(center), rules.minimum_step)
    view_ratio, camera_ratio = disagreement/ratio, uncertainty/ratio
    score = float(confidence * np.clip(1-view_ratio/2, 0, 1) * np.clip(1-camera_ratio, 0, 1))
    info = {"step_by_view_and_camera": measured.tolist(), "requested_depth_step": center,
            "camera_uncertainty": uncertainty, "view_disagreement": disagreement, "confidence": score,
            "contour_confidence": confidence, "support_rows_by_view": visible}
    if min(visible) < rules.minimum_region_rows:
        reason = "insufficient projected regional visibility"
    elif np.min(np.abs(reference)) < rules.minimum_step or reference[0]*reference[1] <= 0:
        reason = "oblique views do not corroborate a nonzero signed change"
    elif camera_ratio > rules.maximum_camera_ratio or np.min(measured*np.sign(center)) <= 0:
        reason = "camera sensitivity changes the regional evidence"
    elif view_ratio > rules.maximum_view_ratio or score < rules.minimum_confidence:
        reason = "regional confidence below threshold"
    else:
        reason = None
    info["reason"] = reason
    return info


def error_rows(delta, frames, selected):
    with torch.no_grad():
        pixels, _ = project_delta(delta, frames)
    rows = []
    for cue, pts, edges, scale, _ in selected:
        err = (pts[:, 0].numpy() - contour_pixels(pixels, cue, pts, edges)) / scale
        curve = remove_line(err, pts[:, 1].numpy())
        rows.append([float(np.sqrt(np.mean(err**2))), float(np.sqrt(np.mean(curve**2)))])
    return np.asarray(rows)


def adapt(model, views, baseline, outlines, rules=Rules()):
    """Return B intact when bilateral contours or camera support are insufficient."""
    if len(views) != 3:
        raise ValueError("Adaptive refinement expects exactly three views")
    points = np.asarray(baseline["positions"], dtype=np.float32)
    triangles = model.triangles
    edges = mesh_edges(triangles)
    zero = torch.zeros_like(torch.from_numpy(points))
    moves = geometry_support(model, points)
    areas = {name: {"accepted": False, "reason": "no accepted bilateral contour"}
             for name in (*DORSAL_SPANS, *PROTECTED)}
    metadata = {"accepted": False, "regions": areas, "camera": None, "contour_views": []}
    if len({cue.view for cue in outlines if cue.view != 0}) < 2:
        metadata["reason"] = "two distinct oblique exterior contours are required"
        return baseline, metadata

    nominal, cameras = estimate_cameras(model, views, baseline)
    both = torch_frames(nominal)
    metadata["camera"] = cameras
    yaws = [cam["yaw_deg"] for cam in cameras]
    if abs(yaws[0]) > rules.maximum_frontal_yaw or min(map(abs, yaws[1:])) < rules.minimum_oblique_yaw or yaws[1]*yaws[2] >= 0:
        metadata["reason"] = "camera estimates do not support two opposing oblique views"
        return baseline, metadata

    inputs = np.array([np.asarray(v.landmarks) * [v.width, v.height] for v in views])
    pixels, _ = project_delta(zero, both)
    selected, rejected = select_cues(outlines, pixels, edges, nasal_window(model.template.numpy()), inputs)
    selected.sort(key=lambda cue: cue[0].view)
    metadata["contour_views"] = [item[0].view for item in selected]
    metadata["rejected_outline"] = rejected
    if metadata["contour_views"] != [1, 2]:
        metadata["reason"] = "bilateral contours failed nasal ownership checks"
        return baseline, metadata

    for region, labels in PROTECTED.items():
        metadata["regions"][region] = {"accepted": False, "confidence": 0.,
            "visible_contour_rows": [sum(label in labels for label in pts[-1]) for pts in selected],
            "reason": "external contours do not isolate a reliable local surface constraint here"}
    variants = [both]
    for scale in (.95, 1.05):
        candidate, _ = estimate_cameras(model, views, baseline, group="upper", focal_scale=scale)
        variants.append(torch_frames(candidate))
    for name, basis in moves.items():
        areas[name] = assess(contour_evidence(basis, variants, selected), rules)
        areas[name]["accepted"] = False
    eligible = sorted((name for name in moves if areas[name]["reason"] is None),
                      key=lambda name: areas[name]["confidence"], reverse=True)
    if not eligible:
        metadata["reason"] = "no region passed the evidence gate"
        return baseline, metadata

    mask = np.isin(model.ids, NOSE)
    lower = np.isin(model.ids, LOWER_LANDMARKS)
    spans = torch.as_tensor([eye_span(row) for row in inputs], dtype=torch.float32)
    target = torch.as_tensor(inputs[:, model.ids], dtype=torch.float32)
    visibility = torch.as_tensor(baseline["metrics"]["quality"]["noseVisibility"], dtype=torch.float32)
    def landmark_error(delta):
        difference = ((landmark_pixels(both, delta, model) - target) / spans[:, None, None]).square().sum(-1)
        return ((difference[:, mask] * visibility).sum(1) / visibility.sum(1).clamp_min(1)).sqrt()
    first = landmark_error(zero)
    protected_pixels = landmark_pixels(both, zero, model)[:, lower]
    moving = torch.stack([v[:, 2] != 0 for v in moves.values()]).any(0).numpy()
    crossings = intersecting_pairs(points, triangles, moving)
    accepted = zero
    for name in eligible:
        region = areas[name]
        requested = float(np.clip(region["requested_depth_step"], -rules.maximum_step, rules.maximum_step))
        base = error_rows(accepted, both, selected)
        tests = []
        for fraction in (1., .75, .50, .25):
            candidate = accepted + moves[name] * (requested*fraction)
            if np.max(np.abs(candidate.numpy())) > rules.maximum_step:
                continue
            err = error_rows(candidate, both, selected)
            if np.min(base[:, 1] - err[:, 1]) < rules.minimum_curvature_gain:
                tests.append("paired contour curvature")
                continue
            if np.max(err[:, 0] - base[:, 0]) > rules.maximum_raw_degradation:
                tests.append("raw contour agreement")
                continue
            if any(np.max(error_rows(candidate, v, selected)[:, 1] - error_rows(accepted, v, selected)[:, 1]) > .0005
                   for v in variants[1:]):
                tests.append("alternate camera contours")
                continue
            if (landmark_error(candidate) > first + rules.maximum_nasal_landmark_degradation).any():
                tests.append("three-view landmark agreement")
                continue
            if not torch.equal(landmark_pixels(both, candidate, model)[:, lower], protected_pixels):
                tests.append("protected tip, alae and base")
                continue
            checks = valid_mesh(points, points+candidate.numpy(), triangles, moving, crossings)
            if checks["new_crossings"] or checks["flipped_or_degenerate"]:
                tests.append("mesh validity")
                continue
            accepted = candidate
            region.update(accepted=True, reason=None, depth_step=requested*fraction, mesh=checks,
                          contour_before=base.tolist(), contour_after=err.tolist())
            break
        if not region["accepted"]:
            region["reason"] = "candidate failed acceptance checks"
            region["candidate_rejections"] = sorted(set(tests))
    metadata["accepted"] = any(region["accepted"] for region in areas.values())
    if not metadata["accepted"]:
        metadata["reason"] = "no geometrically safe supported candidate"
        return baseline, metadata

    result = build_result(model, baseline, accepted, both)
    result["metrics"] = {**result["metrics"], "focal": [frame[2] for frame in nominal],
                         "distance": [row["distance_model_units"] for row in cameras]}
    metadata["max_displacement"] = float(accepted.abs().max())
    return result, metadata
