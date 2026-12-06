"""Compare A/B/C/D and isolated pretrained Pixel3DMM fitting variants."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch

from backend.flame import FlameModel, NOSE, fit
from experiments.nose_45.analysis import anchor, camera_with_delta, regional_vertices
from experiments.nose_45.render import board, project_camera, raster, vertex_normals
from experiments.nose_d.camera import estimate_cameras
from experiments.nose_d.correspondence import get_matches, nose_crops
from experiments.nose_d.refinement import refine_nose
from experiments.nose_silhouette.evaluate import contour_metrics
from experiments.nose_silhouette.observations import exterior_path
from experiments.nose_silhouette.refine import fit_silhouette, mesh_edges, recover_frame
from experiments.pixel3dmm.benchmark import load_baseline, profile_curve, rms
from .fixtures import ANGLES
from .refine import normalize_xy, projected_visible, read_maps, refine, select_observations


OPTIMIZERS = {"E0": "control", "E-UV": "uv", "E-N": "normal", "E-UV+N": "uv+normal",
              "E-sırt": "uv+normal+curve"}
LANDMARK_GROUPS = {"bridge": [168, 6], "hump": [195], "dorsum": [197, 195, 5], "tip": [4],
                   "base": [2], "alae": [129, 98, 97, 326, 327, 358]}
HEADERS = ("Ön", "Sağ çapraz", "Sol çapraz")


def centerline(mesh, triangles, xy):
    corners = mesh[triangles]
    a, b, c = corners.transpose(1, 0, 2)
    d = (b[:, 1]-c[:, 1])*(a[:, 0]-c[:, 0]) + (c[:, 0]-b[:, 0])*(a[:, 1]-c[:, 1])
    safe = np.where(np.abs(d) > 1e-12, d, 1)
    heights = []
    for x, y in xy:
        u = ((b[:, 1]-c[:, 1])*(x-c[:, 0]) + (c[:, 0]-b[:, 0])*(y-c[:, 1])) / safe
        v = ((c[:, 1]-a[:, 1])*(x-c[:, 0]) + (a[:, 0]-c[:, 0])*(y-c[:, 1])) / safe
        w = 1-u-v
        inside = (np.minimum(np.minimum(u, v), w) >= -1e-7) & (np.abs(d) > 1e-12)
        if not inside.any():
            raise ValueError("Centerline samples missed the mesh")
        heights.append(np.max((u*a[:, 2] + v*b[:, 2] + w*c[:, 2])[inside]))
    return np.asarray(heights)


def dorsal_track(model):
    neutral = anchor(model.template.numpy(), model)
    lo = neutral[model.ids == 4][0]
    hi = neutral[model.ids == 168][0]
    return lo[:2] + np.outer(np.linspace(.16, .85, 47), hi[:2]-lo[:2])


def geometry_metrics(model, points, truth):
    xy = dorsal_track(model)
    z0, z1 = (centerline(mesh, model.triangles, xy) for mesh in (truth, points))
    u = np.linspace(0, 1, len(xy))
    relative = [value - (value[0] + u * (value[-1]-value[0])) for value in (z0, z1)]
    peak = int(np.argmax(np.abs(relative[0])))
    changes = anchor(points - truth, model)
    candidates, _ = regional_vertices(model)
    # Signed difference from a chord can be measured even when a nose is concave.
    metrics = {
        "dorsum_depth_rms": rms(z1-z0),
        "dorsum_shape_rms_after_chord": rms(relative[1]-relative[0]),
        "dorsum_second_difference_rms": rms(np.diff(z1-z0, n=2)),
        "hump_truth_at_reference_peak": float(relative[0][peak]),
        "hump_fit_at_reference_peak": float(relative[1][peak]),
        "hump_height_absolute_error": float(abs(relative[1][peak]-relative[0][peak])),
        "max_convex_height_truth": float(relative[0].max()),
        "max_convex_height_fit": float(relative[1].max()),
        "tip_projection_signed_error": float(changes[model.ids == 4, 2][0]),
        "tip_lateral_signed_error": float(changes[model.ids == 4, 0][0]),
        "alae_asymmetry_signed_error": float(changes[model.ids == 98, 2][0]-changes[model.ids == 327, 2][0]),
        "nasal_vertex_rms": rms(np.linalg.norm((points-truth)[candidates], axis=1)),
        "nasal_landmark_3d_rms": rms(np.linalg.norm(changes[np.isin(model.ids, NOSE)], axis=1)),
        "regional_anchor_3d_rms": {label: rms(np.linalg.norm(changes[np.isin(model.ids, ids)], axis=1))
                                    for label, ids in LANDMARK_GROUPS.items()},
        "oblique_outer_profile_rms": {
            str(angle): rms(profile_curve(points, model.triangles, xy[:, 1], np.deg2rad(angle)) -
                            profile_curve(truth, model.triangles, xy[:, 1], np.deg2rad(angle)))
            for angle in (45, -45)
        },
    }
    return metrics, relative


def dense_against_truth(model, truth, views, boxes, maps, uv_coords, valid):
    geometry = truth["points"]
    vertices, regions = regional_vertices(model)
    reference_normals = vertex_normals(geometry, model.triangles)
    trace_xy = dorsal_track(model)
    trace_z = centerline(geometry, model.triangles, trace_xy)
    trace_points = np.column_stack((trace_xy, trace_z))
    trace_normal = -np.degrees(np.arctan(np.gradient(trace_z, trace_xy[:, 1])))
    dx_dy = np.gradient(trace_xy[:, 0], trace_xy[:, 1])
    diagnostics = []
    for index, (view, box, maps_row) in enumerate(zip(views, boxes, maps)):
        uv, _, normals, _, mask = maps_row
        pixel, visible, _ = projected_visible(truth["cameras"][index], truth["focal"][index], (view.width, view.height),
                                              model.triangles, vertices, reference_normals,
                                              truth["rotations"][index].T, box, mask)
        x, y = np.clip(pixel[vertices].astype(int), 0, 511).T
        normal_dot = (reference_normals[vertices] * normals[y, x]).sum(axis=1).clip(-1, 1)
        angular = np.degrees(np.arccos(normal_dot))
        uv_error = np.linalg.norm(uv[y, x] - uv_coords[vertices], axis=1)
        report = {}
        for name in np.unique(regions):
            visible_region = visible & (regions == name)
            uv_region = visible_region & np.isin(vertices, valid)
            report[str(name)] = {
                "visible": int(visible_region.sum()), "canonical_uv_count": int(uv_region.sum()),
                "normal_angle_median_deg": float(np.median(angular[visible_region])) if visible_region.any() else None,
                "uv_distance_median": float(np.median(uv_error[uv_region])) if uv_region.any() else None,
            }
        rotation = truth["rotations"][index]
        transform = rotation.T * [1, 1, -1]
        shift = truth["cameras"][index][0] - geometry[0] @ transform
        camera = trace_points @ transform + shift
        projected_dorsum = normalize_xy(project_camera(camera, float(truth["focal"][index]),
                                                        (view.width, view.height)), box)
        xx, yy = np.clip(projected_dorsum.astype(int), 0, 511).T
        # Compare sagittal orientation only on visible, forward-facing samples.
        projected_mesh = normalize_xy(project_camera(truth["cameras"][index], float(truth["focal"][index]),
                                                      (view.width, view.height)), box)
        _, z, _ = raster(truth["cameras"][index], projected_mesh, model.triangles, (512, 512), draw=False)
        measured = normals[yy, xx]
        keep = (np.isfinite(z[yy, xx]) & (camera[:, 2] - z[yy, xx] < .0018) &
                mask[yy, xx] & (measured[:, 2] > .20))
        orientation = np.degrees(np.arctan2(measured[:, 1] + dx_dy*measured[:, 0], measured[:, 2]))
        adjacency = keep[1:] & keep[:-1]
        report["dorsal_sagittal_normal"] = {
            "visible_steps": int(keep.sum()),
            "orientation_rms_deg": rms(orientation[keep]-trace_normal[keep]) if keep.any() else None,
            "step_change_rms_deg": rms(np.diff(orientation-trace_normal)[adjacency]) if adjacency.any() else None,
        }
        diagnostics.append(report)
    return diagnostics


def reference_outlines(model, reference, views, boxes):
    if reference is None:
        return []
    nasal_faces = np.isin(model.triangles, regional_vertices(model)[0]).any(axis=1)
    contours = []
    for index, (view, box) in enumerate(zip(views, boxes)):
        points = reference["cameras"][index]
        focal = reference["focal"][index]
        pixels = normalize_xy(project_camera(points, focal, (view.width, view.height)), box)
        _, depth, faces = raster(points, pixels, model.triangles, (512, 512))
        contours.append(visible_contour(depth, faces, nasal_faces))
    return nasal_faces, contours


def pixel_errors(model, frames, source, target, views, boxes, reference=None, contours=None):
    delta = target - source
    projected = []
    errors = []
    for index, (frame, view, box) in enumerate(zip(frames, views, boxes)):
        camera = camera_with_delta(frame, delta)
        size = frame[3]
        xy = project_camera(anchor(camera, model), frame[2], size)
        selection = np.isin(model.ids, NOSE)
        gt = np.asarray(view.landmarks)[model.ids] * size
        entry = {"nose_landmarks_px": rms(np.linalg.norm(xy[selection]-gt[selection], axis=1))}
        if reference is not None:
            # Project each mesh through the fixed, known synthetic camera. Fitted poses
            # and principal points cannot absorb depth or contour error in this metric.
            r = reference["rotations"][index]
            ref_camera = reference["cameras"][index] + ((target-reference["points"]) @ r.T) * [1, 1, -1]
            ref_focal = reference["focal"][index]
            candidate_px = normalize_xy(project_camera(ref_camera, ref_focal, size), box)
            nasal, visible = contours
            visible_faces = visible[index]
            fit_edges = []
            if len(visible_faces):
                _, depths, faces = raster(ref_camera, candidate_px, model.triangles, (512, 512))
                fit_edges = visible_contour(depths, faces, nasal)
            if len(fit_edges):
                entry["rendered_nose_outline_symmetric_px"] = rms(np.r_[cKDTree(visible_faces).query(fit_edges)[0],
                                                                      cKDTree(fit_edges).query(visible_faces)[0]])
            else:
                entry["rendered_nose_outline_symmetric_px"] = None
            entry["reference_nose_outline_pixels"] = len(visible_faces)
        projected.append(camera)
        errors.append(entry)
    return projected, errors


def visible_contour(depth, faces, nasal_faces):
    filled = np.isfinite(depth)
    rim = filled & ~cv2.erode(filled.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    y, x = np.nonzero(rim)
    selected = nasal_faces[faces[y, x]]
    return np.column_stack((x[selected], y[selected]))


def evaluate_case(case, model, baseline, upstream, manual=None):
    metadata = json.loads((case / "views.json").read_text())
    views = [SimpleNamespace(**row) for row in metadata["views"]]
    boxes = metadata["boxes"]
    images = [Image.open(case / f"source-{i}.png").convert("RGB") for i in range(3)]
    maps = read_maps(case)
    truth_path = case / "truth.npz"
    truth = None
    if truth_path.is_file():
        with np.load(truth_path, allow_pickle=False) as loaded:
            truth = dict(loaded)
    outlines = []
    for i, (image, view) in enumerate(zip(images, views)):
        rgb = np.asarray(image, dtype=np.float32) / 255
        contour, _ = exterior_path(rgb, view.landmarks, i, backdrop=rgb[0, 0] if truth is not None else None)
        if contour is not None:
            outlines.append(contour)
    durations = {}
    def timed(name, function, *args):
        start = perf_counter()
        result = function(*args)
        durations[name] = perf_counter() - start
        return result
    a = timed("A", baseline, model, views)
    b = timed("B", fit, model, views)
    c, _ = timed("C_after_B", fit_silhouette, model, views, b, outlines)
    base = np.asarray(b["positions"])
    frames, camera_info = timed("camera_after_B", estimate_cameras, model, views, b)
    matches, _, _, _ = timed("D_matches", get_matches, model, views, images, base, frames)
    d, _ = timed("D_after_matches", refine_nose, model, views, b, frames, outlines, matches)
    coords = np.load(upstream / "assets/flame_uv_coords.npy", allow_pickle=False).copy()
    coords[:, 1] = 1 - coords[:, 1]
    valid = np.load(upstream / "assets/uv_valid_verty_noEyes_noEyeRegion_debug_wEars.npy", allow_pickle=False)
    uv, normal, observations = timed("E_observations", select_observations, model, b, frames, maps, boxes, coords, valid)
    methods = {"A": a, "B": b, "C": c, "D": d}
    checks = {}
    for name, mode in OPTIMIZERS.items():
        methods[name], checks[name] = timed(name, refine, model, views, b, frames, outlines, boxes, uv, normal, mode)
    results, curves, detail, full = {}, {}, [], []
    manual_edges = torch.from_numpy(mesh_edges(model.triangles)) if manual else None
    if truth is not None:
        geometry = truth["points"]
        detail.append(("3B referans", []))
        full.append(("3B referans", []))
    crops = nose_crops(model, views, frames)
    reference_contours = reference_outlines(model, truth, views, boxes)
    for name, result in methods.items():
        mesh = np.asarray(result["positions"])
        measured_frames = recover_frame(model, result, views) if name in ("A", "B", "C") else frames
        anchored = mesh if name in ("A", "B", "C") else base
        _, per_view = pixel_errors(model, measured_frames, anchored, mesh, views, boxes, truth, reference_contours)
        results[name] = {"landmarks_and_contours": per_view}
        if manual:
            metric = contour_metrics(result, views, manual["points"], manual_edges, manual["view"], manual["side"])
            results[name]["manual_holdout_contour"] = {
                key: value for key, value in metric.items() if key != "prediction"
            }
        if truth is not None:
            metrics, profile = geometry_metrics(model, mesh, geometry)
            results[name]["geometry"] = metrics
            curves[name] = profile[1].tolist()
            curves["reference"] = profile[0].tolist()
        detail.append((name, []))
        full.append((name, []))
    for i, (frame, crop) in enumerate(zip(frames, crops)):
        size = frame[3]
        f = float(frame[2])
        if truth is not None:
            true_frame = (truth["cameras"][i], truth["rotations"][i].T, float(truth["focal"][i]), size, 0.)
            gray, _, _ = raster(true_frame[0], project_camera(true_frame[0], true_frame[2], size), model.triangles, size)
            full[0][1].append(gray)
            detail[0][1].append(gray.crop(crop))
        else:
            true_frame = frame
        comparison_origin = geometry if truth is not None else base
        for row, detail_row in zip(full[-len(methods):], detail[-len(methods):]):
            mesh = np.asarray(methods[row[0]]["positions"])
            camera = camera_with_delta(true_frame, mesh - comparison_origin)
            gray, _, _ = raster(camera, project_camera(camera, true_frame[2], size), model.triangles, size)
            row[1].append(gray)
            detail_row[1].append(gray.crop(crop))
    headers = [f"{name} {angle:+d}°" for name, angle in zip(HEADERS, ANGLES)] if truth is not None else HEADERS
    board(case / "grey-closeups.jpg", f"{case.name} · Burun yakın plan",
          "Tüm ağlar aynı kamera ve büyütme ile çizildi.", headers, detail, (215, 146))
    board(case / "grey-heads.jpg", f"{case.name} · Dokusuz kafa",
          "Sabit perspektif. E0 yalnızca landmark ve uygun kontur kullanır.", headers, full, (210, 188))
    row_names = ("Girdi", "UV", "Normal")
    rows = [(title, [Image.open(case / f"{prefix}-{i}.png") for i in range(3)])
            for title, prefix in zip(row_names, ("input", "uv_map", "normals"))]
    board(case / "pixel-maps.jpg", f"{case.name} · Pixel3DMM",
          "Resmî ağırlıklardan üç ayrı görünümün UV ve normal haritası.", headers, rows, (225, 225))
    return {"case": case.name, "camera": camera_info, "durations_seconds": durations, "checks": checks,
            "learned_observations": observations, "patch_matches_D": len(matches), "methods": results,
            "dorsum_chord_curves": curves,
            "map_errors_at_known_projection": dense_against_truth(model, truth, views, boxes, maps, coords, valid)
            if truth is not None else None}


def run(args):
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    model = FlameModel.load(args.model)
    baseline = load_baseline(args.baseline)
    manual = json.loads(args.manual_annotations.read_text()) if args.manual_annotations else {}
    for case in sorted(args.cases.iterdir()):
        if not case.is_dir() or (args.case and case.name not in args.case):
            continue
        print(f"Running {case.name}", flush=True)
        result = evaluate_case(case, model, baseline, args.upstream, manual.get(case.name))
        (case / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        print(f"Completed {case.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--manual-annotations", type=Path, help="Held-out pixel points indexed by case.")
    run(parser.parse_args())
