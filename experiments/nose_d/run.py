"""Run the offline A/B/C/D comparison on two real sets or calibrated synthetic views."""

import argparse
import json
from pathlib import Path
import platform
import resource
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image
from types import SimpleNamespace

from backend.flame import NOSE, FlameModel, exp_rotation, fit, project
from experiments.nose_45.analysis import anchor, camera_with_delta, regional_vertices
from experiments.nose_45.render import board, draw_points, project_camera, raster, vertex_normals
from experiments.nose_45.run import VIEW_NAMES, measure_landmarks
from experiments.nose_silhouette.evaluate import contour_metrics
from experiments.nose_silhouette.observations import exterior_path, read_photo
from experiments.nose_silhouette.refine import fit_silhouette, mesh_edges, nasal_window, recover_frame
from experiments.pixel3dmm.benchmark import load_baseline, load_synthetic, profile_curve, rms, synthetic_surface_views

from .camera import estimate_cameras
from .correspondence import get_matches, nose_crops
from .refinement import refine_nose


def make_synthetic(model, variant):
    views, truth = load_synthetic(model)
    fixture = synthetic_surface_views(model, views, truth)
    torch_angles = torch.deg2rad(torch.tensor([0., 45., -45.]))
    rotations = exp_rotation(torch.stack([torch_angles * 0, torch_angles, torch_angles * 0], dim=1))
    geometry = np.asarray(fixture["opened_views"], dtype=np.float32)
    shift, distance, focal = [torch.tensor(fixture[key]) for key in ("shift", "distance", "focal")]
    ref = model.template.numpy()
    if variant == "asymmetric":
        offsets = np.zeros_like(truth)
        ref_nose = anchor(ref, model)
        for mp_id, width, amount, axis in (
            (195, [.009, .012, .013], .0033, 2),
            (4, [.008, .009, .011], -.0031, 2),
            (98, [.006, .006, .009], -.0028, 0),
            (2, [.007, .005, .010], .0015, 1),
        ):
            reference = ref_nose[model.ids == mp_id][0]
            offsets[:, axis] += amount * np.exp(-.5 * np.sum(((ref - reference) / width) ** 2, axis=1)) * nasal_window(ref)
        truth = truth + offsets
        geometry = geometry + offsets[None]
    xy, depth = project(torch.from_numpy(geometry), rotations, shift, distance, focal)
    images = []
    for i, (yaw, view) in enumerate(zip(torch_angles, views)):
        view.rotation = [0, float(torch.sin(yaw/2)), 0, float(torch.cos(yaw/2))]
        size = view.width, view.height
        camera = np.column_stack((xy[i].numpy() * depth[i, :, None].numpy() / focal[i].item(), depth[i].numpy()))
        uv = project_camera(camera, focal[i].item(), size)
        lm = project_camera(anchor(camera, model), focal[i].item(), size)
        for j, identifier in enumerate(model.ids):
            view.landmarks[identifier] = (lm[j] / size).tolist()
        gray, z, triangle_ids = raster(camera, uv, model.triangles, size)
        yy, xx = np.nonzero(np.isfinite(z))
        # Interpolate a deterministic material-space pattern into each view. The finish is used
        # solely to probe matchability. The comparison boards still show untextured variants.
        face = model.triangles[triangle_ids[yy, xx]]
        tri = uv[face]
        a, b, c = tri.transpose(1, 0, 2)
        p = np.column_stack((xx + .5, yy + .5))
        det = (b[:, 1]-c[:, 1]) * (a[:, 0]-c[:, 0]) + (c[:, 0]-b[:, 0]) * (a[:, 1]-c[:, 1])
        wa = ((b[:, 1]-c[:, 1]) * (p[:, 0]-c[:, 0]) + (c[:, 0]-b[:, 0]) * (p[:, 1]-c[:, 1])) / det
        wb = ((c[:, 1]-a[:, 1]) * (p[:, 0]-c[:, 0]) + (a[:, 0]-c[:, 0]) * (p[:, 1]-c[:, 1])) / det
        bary = np.column_stack((wa, wb, 1-wa-wb)) / camera[face, 2]
        spot = (ref[face] * (bary / bary.sum(axis=1, keepdims=True))[..., None]).sum(axis=1)
        x, y, z_dense = spot.T
        pattern = 17 * np.sin(660*x + 155*y) * np.sin(391*y - 300*z_dense) + 13 * np.cos(230*z_dense + 520*y + 410*x)
        rgb = np.array(gray)
        values = rgb[yy, xx, 0].astype(float) * [.87, 1.07, .94][i] + pattern
        rgb[yy, xx] = values.clip(0, 255).astype(np.uint8)[:, None]
        images.append(Image.fromarray(rgb))
    return views, images, truth


def capture_fit(function, *args):
    start = perf_counter()
    result = function(*args)
    return result, round(perf_counter()-start, 5)


def profile_method(method, args, model, views, images, outlines):
    start = perf_counter()
    if method == "A":
        load_baseline(args.baseline)(model, views)
    else:
        b = fit(model, views)
        if method == "C":
            fit_silhouette(model, views, b, outlines)
        if method == "D":
            frames, _ = estimate_cameras(model, views, b)
            matches, _, _, _ = get_matches(model, views, images, np.asarray(b["positions"]), frames)
            refine_nose(model, views, b, frames, outlines, matches)
    scale = 1024 ** (2 if platform.system() == "Darwin" else 1)
    output = {"method": method, "seconds": perf_counter() - start,
              "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale}
    (args.output / f"profile-{method}.json").write_text(json.dumps(output, indent=2) + "\n")


def result_metrics(model, result, views, frames, visibility, manual, side, truth):
    points = np.asarray(result["positions"])
    projected = [project_camera(anchor(base, model), focal, size) for base, _, focal, size, _ in frames]
    scores = {"landmarks": measure_landmarks(np.asarray(projected), views, model, visibility)}
    if manual is not None:
        contours = contour_metrics(result, views, manual, torch.from_numpy(mesh_edges(model.triangles)), 2, side)
        scores["manual_left_contour"] = {k: v for k, v in contours.items() if k != "prediction"}
    if truth is not None:
        delta = anchor(points-truth, model)
        idx = np.isin(model.ids, [4, 2])
        scores["geometry_3d"] = {"nose_anchor_rms": rms(np.linalg.norm(delta[np.isin(model.ids, NOSE)], axis=1)),
                                  "tip_and_base_rms": rms(np.linalg.norm(delta[idx], axis=1)),
                                  "tip_and_base_depth_rms": rms(delta[idx, 2])}
        candidates, _ = regional_vertices(model)
        scores["geometry_3d"]["nasal_surface_vertex_rms"] = rms(np.linalg.norm((points-truth)[candidates], axis=1))
        regions = {"bridge": [168, 6], "dorsum": [197, 195, 5], "tip": [4], "base": [2],
                   "alae": [129, 98, 97, 326, 327, 358]}
        scores["geometry_3d"]["regions"] = {
            key: rms(np.linalg.norm(delta[np.isin(model.ids, ids)], axis=1)) for key, ids in regions.items()
        }
        z_y = anchor(truth, model)[np.isin(model.ids, [2, 168]), 1]
        heights = np.linspace(z_y.min(), z_y.max(), 45)
        scores["fitting_angle_contour_3d_units"] = {
            str(yaw): rms(profile_curve(points, model.triangles, heights, np.deg2rad(yaw))
                          - profile_curve(truth, model.triangles, heights, np.deg2rad(yaw)))
            for yaw in (-45, 45)
        }
        scores["held_out_contour_3d_units"] = {
            str(yaw): rms(profile_curve(points, model.triangles, heights, np.deg2rad(yaw))
                          - profile_curve(truth, model.triangles, heights, np.deg2rad(yaw)))
            for yaw in (-60, -30, 30, 60)
        }
        fixed_size = (800, 1000)
        focal, distance = 1.25, .65
        held_out = {}
        selected = np.isin(model.ids, NOSE)
        for yaw in (-60, -30, 30, 60):
            rotation = exp_rotation(torch.tensor([[0, np.deg2rad(yaw), 0]], dtype=torch.float32))[0].numpy()
            transform = lambda p: (p @ rotation.T) * [1, 1, -1] + [0, 0, distance]
            reference = project_camera(anchor(transform(truth), model), focal, fixed_size)
            observed = project_camera(anchor(transform(points), model), focal, fixed_size)
            held_out[str(yaw)] = rms(np.linalg.norm((observed-reference)[selected], axis=1))
        scores["held_out_nose_reprojection_px"] = held_out
    return scores


def draw_boards(model, methods, frames, start, views, images, output, label, camera_rows):
    crops = nose_crops(model, views, frames)
    photos = [image.crop(crop) for image, crop in zip(images, crops)]
    rows = [("Kaynak", photos)]
    full_rows = [("Kaynak", images)]
    overlays = []
    nose = np.isin(model.ids, NOSE)
    for method, result in methods.items():
        delta = np.asarray(result["positions"]) - start
        detail, overlay, full = [], [], []
        for image, crop, frame, view in zip(photos, crops, frames, views):
            _, _, f, size, _ = frame
            camera = camera_with_delta(frame, delta)
            uv = project_camera(camera, f, size)
            gray, depth, _ = raster(camera, uv, model.triangles, size, crop)
            detail.append(gray)
            small_size = tuple(round(side * 445 / size[1]) for side in size)
            whole, _, _ = raster(camera, project_camera(camera, f, small_size), model.triangles, small_size)
            full.append(whole)
            mask = Image.fromarray((np.isfinite(depth) * 134).astype(np.uint8))
            superimposed = Image.composite(gray, image, mask)
            pred = project_camera(anchor(camera, model), f, size)
            draw_points(superimposed, np.asarray(view.landmarks)[model.ids[nose]] * size, crop, "#4fe1c9")
            draw_points(superimposed, pred[nose], crop, "#ffc28b")
            overlay.append(superimposed)
        rows.append((method, detail))
        full_rows.append((method, full))
        overlays.append((method, overlay))
    headers = [f"{name} ({row['yaw_deg']:+.1f}°)" for name, row in zip(VIEW_NAMES, camera_rows)]
    board(output / "gri-yakin-plan.jpg", f"{label} · A/B/C/D burun karşılaştırması",
          "Kaynak kadrajı ve D'nin kamera perspektifi bütün yöntemlerde aynı.", headers, rows, (300, 276))
    board(output / "gri-tam-kadraj.jpg", f"{label} · A/B/C/D ortak kamera karşılaştırması",
          "Kaynak ve mesh kadrajları aynı perspektif ve ölçeği kullanır.", headers, full_rows, (300, 290))
    board(output / "izdusum.jpg", f"{label} · Kaynak fotoğrafta model izdüşümü",
          "Turkuaz gözlenen landmark, turuncu projeksiyon. Örtülü noktalar tanı amaçlı gösterilir.", headers, overlays, (300, 260))


def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    model = FlameModel.load(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        views, images, truth = make_synthetic(model, args.synthetic)
    else:
        views = [SimpleNamespace(**view) for view in json.loads(args.input.read_text())["views"]]
        if len(views) != 3:
            raise ValueError("Three views are required.")
        images = [Image.fromarray(np.rint(read_photo(path, (v.width, v.height))[0] * 255).astype(np.uint8))
                  for path, v in zip(args.photos, views)]
        truth = None
    outlines = []
    detection = []
    for i, (image, view) in enumerate(zip(images, views)):
        pixels = np.asarray(image, dtype=np.float32) / 255
        sample, note = exterior_path(pixels, view.landmarks, i, backdrop=pixels[0, 0] if truth is not None else None)
        detection.append(note)
        if sample is not None:
            outlines.append(sample)
    if args.profile:
        profile_method(args.profile, args, model, views, images, outlines)
        return
    a, time_a = capture_fit(load_baseline(args.baseline), model, views)
    b, time_b = capture_fit(fit, model, views)
    (c, c_info), time_c_after_b = capture_fit(fit_silhouette, model, views, b, outlines)
    (frames, camera), camera_time = capture_fit(estimate_cameras, model, views, b)
    b_positions = np.asarray(b["positions"])
    (matches, regions, sift, coarse_matches), matching_time = capture_fit(get_matches, model, views, images, b_positions, frames)
    (d, d_info), local_time = capture_fit(refine_nose, model, views, b, frames, outlines, matches)
    (d_without_dense, ablation_info), ablation_time = capture_fit(refine_nose, model, views, b, frames, outlines, [])
    # The no-dense variant is evaluated with the same D cameras, including the two hidden-angle tests.
    def match_error(candidates):
        if truth is None or not candidates:
            return None
        vertices = [match.vertex for match in candidates]
        normals = vertex_normals(b_positions, model.triangles)[vertices]
        ground = ((truth[vertices] - b_positions[vertices]) * normals).sum(axis=1)
        return {"count": len(candidates), "before": rms(ground),
                "after": rms(ground - np.array([match.normal_offset for match in candidates]))}
    manual = json.loads(args.manual.read_text()) if args.manual else None
    visible_ids = b["metrics"]["quality"]["noseSourceIndices"]
    order = [visible_ids.index(key) for key in model.ids if key in visible_ids]
    visibility = np.asarray(b["metrics"]["quality"]["noseVisibility"])[:, order]
    methods = {"A": a, "B": b, "C": c, "D": d}
    scores = {}
    for key, result in methods.items():
        current = [(camera_with_delta(frame, np.asarray(d["positions"]) - b_positions), *frame[1:]) for frame in frames] if key == "D" else recover_frame(model, result, views)
        scores[key] = result_metrics(model, result, views, current, visibility, manual, args.side, truth)
    no_dense_frames = [(camera_with_delta(frame, np.asarray(d_without_dense["positions"]) - b_positions), *frame[1:]) for frame in frames]
    scores["D_without_dense"] = result_metrics(model, d_without_dense, views, no_dense_frames, visibility, manual, args.side, truth)
    sensitivity = {}
    for name, shape, group, scale in (("template", "template", "all", 1), ("upper_only", "fitted", "upper", 1),
                                      ("focal_minus_10_percent", "fitted", "all", .9), ("focal_plus_10_percent", "fitted", "all", 1.1)):
        _, rows = estimate_cameras(model, views, b, shape, group, scale)
        sensitivity[name] = rows
    if truth is not None:
        # Ground truth is kept outside the fitting calls.
        for row, angle in zip(camera, (0,45,-45)):
            row["known_yaw_deg"] = angle
            row["yaw_error_deg"] = row["yaw_deg"] - angle
    memory_scale = 1024 ** (2 if platform.system() == "Darwin" else 1)
    data = {"camera": camera, "camera_sensitivity": sensitivity, "scores": scores,
            "dense_matches": {"opencv": cv2.__version__, "regions": regions, "sift_pairs": sift,
                              "surface_constraints": [vars(match) for match in matches],
                              "synthetic_normal_offset_check": match_error(matches),
                              "synthetic_coarse_normal_offset_check": match_error(coarse_matches)},
            "outlines": detection, "method_c": c_info, "method_d": d_info, "method_d_ablation": ablation_info,
            "runtime_s": {"A": time_a, "B": time_b, "C_from_b": time_c_after_b, "D_camera": camera_time,
                          "D_matching_and_sift": matching_time, "D_local": local_time, "D_without_dense_local": ablation_time},
            "combined_process_peak_rss_mib_before_render": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / memory_scale}
    (args.output / "olcumler.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    (args.output / "D-mesh.json").write_text(json.dumps({"positions": d["positions"], "triangles": d["triangles"],
                                                         "sourceIndices": d["sourceIndices"], "kind": "experimental"}))
    draw_boards(model, methods, frames, b_positions, views, images, args.output, args.label, camera)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=Path("backend/models/flame-2023-open.npz"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--photos", type=Path, nargs=3)
    parser.add_argument("--manual", type=Path)
    parser.add_argument("--side", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--synthetic", choices=("basis", "asymmetric"))
    parser.add_argument("--profile", choices=("A", "B", "C", "D"), help="Measure one method in an independent process.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    if args.synthetic is None and (args.input is None or args.photos is None):
        parser.error("Use --synthetic, or --input with the three existing photos.")
    run(args)


if __name__ == "__main__":
    main()
