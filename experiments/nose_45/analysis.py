"""Camera, sampling and shape diagnostics. Outputs are in pixels or FLAME model units."""

import numpy as np
from scipy.ndimage import map_coordinates, minimum_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from backend.flame import NOSE_REGIONS
from experiments.nose_silhouette.refine import nasal_window
from experiments.pixel3dmm.benchmark import rms
from .render import project_camera, vertex_normals

NOSE_IDS = tuple(index for group in NOSE_REGIONS.values() for index in group)


def anchor(points, model):
    return (points[model.anchor_vertices.numpy()] * model.anchor_weights.numpy()[..., None]).sum(axis=1)


def camera_with_delta(frame, delta):
    xyz, rotation, _, _, _ = frame
    return xyz + (delta @ rotation) * [1, 1, -1]


def regional_vertices(model):
    template = model.template.numpy()
    candidates = np.flatnonzero(nasal_window(template) > .17)
    labels = np.array([region for region, ids in NOSE_REGIONS.items() for _ in ids])
    by_id = np.array([np.flatnonzero(model.ids == i)[0] for i in NOSE_IDS])
    nearest = cKDTree(anchor(template, model)[by_id]).query(template[candidates])[1]
    return candidates, labels[nearest]


def shape_observability(model):
    template = model.template.numpy()
    origin = anchor(template, model)
    x, y, z = template.T
    window = nasal_window(template)
    basis = model.identity.numpy().reshape(-1, model.identity.shape[-1]).astype(np.float64)
    q, _ = np.linalg.qr(basis)
    index = {key: np.flatnonzero(model.ids == key)[0] for key in NOSE_IDS}
    tested = {}
    for name, point_id, width, axis in (
        ("dorsum_curve", 195, [.009, .014, .016], 2),
        ("tip_projection", 4, [.009, .009, .011], 2),
        ("unilateral_ala", 98, [.006, .006, .010], 0),
    ):
        center = origin[index[point_id]]
        bump = .003 * window * np.exp(-.5 * np.sum(((template - center) / width) ** 2, axis=1))
        goal = np.zeros_like(template)
        goal[:, axis] = bump
        predicted = (q @ (q.T @ goal.ravel())).reshape(template.shape)
        delta = predicted - goal
        tested[name] = {
            "peak_target_in_model_units": float(bump.max()),
            "relative_residual": float(np.linalg.norm(delta) / np.linalg.norm(goal)),
            "off_nose_rms": rms(np.linalg.norm(predicted[window == 0], axis=1)),
        }
    nose = np.isin(model.ids, NOSE_IDS)
    embedding_vertices = np.unique(model.anchor_vertices[nose].numpy())
    return {"nasal_anchor_count": int(nose.sum()), "anchor_triangle_unique_vertices": len(embedding_vertices),
            "compact_nasal_candidate_vertices": int((window > .17).sum()), "identity_count": basis.shape[1],
            "best_global_projection_local_targets": tested}


def camera_diagnostics(model, frames, result, views):
    idx = {key: np.flatnonzero(model.ids == key)[0] for key in NOSE_IDS}
    summary = []
    for i, (frame, view, distance) in enumerate(zip(frames, views, result["metrics"]["distance"])):
        base, rotation, focal, size, recovered_rms = frame
        base_lm = anchor(base, model)
        reference = project_camera(base_lm, focal, size)
        nose = np.array(list(idx.values()))
        rest = np.flatnonzero(~np.isin(model.ids, NOSE_IDS))[10:105]
        shifts = {}
        for multiplier in (.9, 1.1):
            alt = base_lm.copy()
            alt[:, 2] += distance * (multiplier - 1)
            scaled_focal = focal * multiplier
            alt_uv = project_camera(alt, scaled_focal, size)
            # Preserve non-nasal translation only; the angle and fit expression are frozen.
            translation = np.median(reference[rest] - alt_uv[rest], axis=0)
            error = np.linalg.norm(alt_uv + translation - reference, axis=1)
            separation = np.linalg.norm(reference[idx[4]] - reference[idx[2]])
            altered_separation = np.linalg.norm(alt_uv[idx[4]] - alt_uv[idx[2]])
            shifts[str(multiplier)] = {
                "face_rms_px": rms(error[rest]), "nose_rms_px": rms(error[nose]),
                "tip_shift_px": float(error[idx[4]]),
                "tip_to_subnasale_pixel_span_change": float(altered_separation - separation),
            }
        raw = np.asarray(view.rotation)
        x, y, z, w = raw / np.linalg.norm(raw)
        raw_yaw = np.degrees(np.arctan2(2 * (x*z + w*y), 1 - 2 * (x*x + y*y)))
        summary.append({"index": i, "mediapipe_yaw_deg": float(raw_yaw),
                        "recovered_yaw_deg": float(np.degrees(np.arctan2(rotation[2, 0], rotation[2, 2]))),
                        "normalized_focal": float(focal), "focal_px": float(focal * size[0]),
                        "distance_model_units": float(distance), "rigid_recovery_rms_model_units": recovered_rms,
                        "focal_and_distance_perturbation": shifts})
    sensitivity = {}
    for multiplier in (.9, 1.1):
        def residual(delta):
            result_px = []
            for frame, distance in zip(frames, result["metrics"]["distance"]):
                base, rotation, focal, size, _ = frame
                points = anchor(base, model)
                reference = project_camera(points, focal, size)
                altered = points.copy()
                altered[:, 2] += distance * (multiplier-1)
                alt_f = focal * multiplier
                base_uv = project_camera(altered, alt_f, size)
                other = ~np.isin(model.ids, NOSE_IDS)
                shift = np.median(reference[other] - base_uv[other], axis=0)
                changed = altered[[idx[4], idx[2]]] + (delta.reshape(2, 3) @ rotation)*[1, 1, -1]
                result_px.extend((project_camera(changed, alt_f, size) + shift - reference[[idx[4], idx[2]]]).ravel())
            return result_px
        outcome = least_squares(residual, np.zeros(6))
        sensitivity[str(multiplier)] = {
            "relative_tip_minus_subnasale_z_shift": float(outcome.x[2] - outcome.x[5]),
            "reprojected_coordinate_rms_px": rms(outcome.fun),
        }
    return {"views": summary, "tip_depth_sensitivity_to_joint_focal_distance": sensitivity,
            "definition": "Controlled B reprojection perturbation, not a measured camera uncertainty interval."}


def visible_nasal_vertices(model, positions, frames, depths, crops):
    candidates, labels = regional_vertices(model)
    normals = vertex_normals(positions, model.triangles)
    visible = []
    for frame, depth, crop in zip(frames, depths, crops):
        base, rotation, focal, size, _ = frame
        coords = project_camera(base[candidates], focal, size) - crop[:2]
        pixels = np.floor(coords).astype(int)
        valid = ((pixels >= 0) & (pixels < [depth.shape[1], depth.shape[0]])).all(axis=1)
        safe = np.maximum(0, np.minimum(pixels, [depth.shape[1]-1, depth.shape[0]-1]))
        # The local minimum favors conservative occlusion decisions around the alar boundary.
        nearest = minimum_filter(depth, size=3)[safe[:, 1], safe[:, 0]]
        n = normals[candidates] @ rotation * [1, 1, -1]
        towards_camera = -(n * base[candidates]).sum(axis=1) / np.linalg.norm(base[candidates], axis=1)
        visible.append(valid & np.isfinite(nearest) & (base[candidates, 2] < nearest + .0016) & (towards_camera > .20))
    return candidates, labels, np.asarray(visible), normals


def dense_patch_trial(frames, images, candidates, labels, visibility, normals, reference_delta=None):
    # CPU-only local plane sweep. The same small world-space patch is projected to each camera.
    # Independently score the front/right and front/left pairs, then check agreement.
    grayscale = [np.asarray(image.convert("L"), dtype=np.float64) for image in images]
    offsets = np.linspace(-.005, .005, 11)
    samples = np.linspace(-.0028, .0028, 7)
    a, b = np.meshgrid(samples, samples)
    rows = []
    agreed_positions = []
    for i in np.flatnonzero(visibility.all(axis=0)):
        vertex = candidates[i]
        n = normals[vertex]
        u = np.cross([0, 1, 0], n)
        magnitude = np.linalg.norm(u)
        if magnitude < .1:
            continue
        u /= magnitude
        v = np.cross(n, u)
        surface = (a.ravel()[:, None] * u + b.ravel()[:, None] * v)
        batch = surface[None] + offsets[:, None, None] * n
        patches = []
        for frame, pixels in zip(frames, grayscale):
            xyz, rotation, focal, size, _ = frame
            camera = xyz[vertex] + (batch.reshape(-1, 3) @ rotation) * [1, 1, -1]
            projected = project_camera(camera, focal, size).reshape(len(offsets), -1, 2)
            patch = map_coordinates(pixels, [projected[..., 1] - .5, projected[..., 0] - .5], order=1,
                                    mode="constant", cval=np.nan)
            patches.append(patch - np.mean(patch, axis=1, keepdims=True))
        if any(not np.isfinite(p).all() or np.std(p[len(offsets)//2]) < 2.4 for p in patches):
            continue
        scores = []
        for other in patches[1:]:
            first = patches[0]
            denom = np.linalg.norm(first, axis=1) * np.linalg.norm(other, axis=1)
            scores.append(np.sum(first * other, axis=1) / np.maximum(denom, 1e-8))
        best = np.argmax(scores, axis=1)
        good = []
        for curve, peak in zip(scores, best):
            alternatives = curve[np.abs(np.arange(len(offsets)) - peak) > 1]
            good.append(0 < peak < len(offsets)-1 and curve[peak] > .68 and curve[peak]-alternatives.max() > .018)
        agreed = bool(all(good) and abs(best[0]-best[1]) <= 1)
        rows.append((labels[i], bool(all(good)), agreed))
        if agreed:
            agreed_positions.append((vertex, float(offsets[best].mean())))
    by_region = {region: {"all_three_visible": int(((labels == region) & visibility.all(axis=0)).sum()),
                          "photometrically_testable": int(sum(label == region for label, _, _ in rows)),
                          "sharp_peak_both_pairs": int(sum(label == region and good for label, good, _ in rows)),
                          "two_pair_agreement": int(sum(label == region and agreed for label, _, agreed in rows))}
                 for region in NOSE_REGIONS}
    validation = None
    if reference_delta is not None and agreed_positions:
        vertices, offsets = zip(*agreed_positions)
        expected = (reference_delta[list(vertices)] * normals[list(vertices)]).sum(axis=1)
        validation = {"accepted_vertex_count": len(vertices), "baseline_normal_error": rms(expected),
                      "plane_sweep_normal_error": rms(np.asarray(offsets) - expected)}
    return {"regions": by_region, "synthetic_validation": validation}
