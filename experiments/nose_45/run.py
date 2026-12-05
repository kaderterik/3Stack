"""Offline comparison using exactly the existing three-view capture protocol."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from backend.flame import NOSE_REGIONS, FlameModel, exp_rotation, fit, project
from experiments.nose_silhouette.evaluate import contour_metrics
from experiments.nose_silhouette.observations import exterior_path, eye_span, read_photo
from experiments.nose_silhouette.refine import fit_silhouette, mesh_edges, nasal_window, outline_at_rows, recover_frame
from experiments.pixel3dmm.benchmark import load_baseline, load_synthetic, rms, synthetic_surface_views

from .analysis import (
    NOSE_IDS, anchor, camera_diagnostics, camera_with_delta, dense_patch_trial,
    shape_observability, visible_nasal_vertices,
)
from .render import board, draw_points, draw_trace, project_camera, raster

VIEW_NAMES = ["Ön", "Sağ çapraz", "Sol çapraz"]


def synthetic_capture(model):
    views, truth = load_synthetic(model)
    prebuilt = synthetic_surface_views(model, views, truth)
    yaw = torch.deg2rad(torch.tensor([0., 45., -45.]))
    rotations = exp_rotation(torch.stack([yaw * 0, yaw, yaw * 0], dim=1))
    surface = torch.tensor(prebuilt["opened_views"])
    shift, distance, focal = (torch.tensor(prebuilt[key]) for key in ("shift", "distance", "focal"))
    projected, depths = project(surface, rotations, shift, distance, focal)
    landmarks = (surface[:, model.anchor_vertices] * model.anchor_weights[None, :, :, None]).sum(2)
    reprojection, _ = project(landmarks, rotations, shift, distance, focal)
    images = []
    for i, view in enumerate(views):
        view.rotation = [0, float((yaw[i]/2).sin()), 0, float((yaw[i]/2).cos())]
        modified = reprojection[i] * torch.tensor([1., -view.width/view.height]) + .5
        for index, anchor_id in enumerate(model.ids):
            view.landmarks[anchor_id] = modified[index].tolist()
        size = (view.width, view.height)
        camera = np.column_stack((projected[i].numpy() * depths[i, :, None].numpy() / focal[i].item(),
                                  depths[i].numpy()))
        image, _, _ = raster(camera, project_camera(camera, focal[i].item(), size), model.triangles, size)
        images.append(image)
    return views, images, truth


def image_nose_crops(model, frames):
    crops = []
    for camera, _, focal, size, _ in frames:
        observations = project_camera(anchor(camera, model), focal, size)
        selected = observations[np.isin(model.ids, NOSE_IDS)]
        span = np.linalg.norm(observations[model.ids == 33][0] - observations[model.ids == 263][0])
        lower = np.floor(selected.min(axis=0) - [span * .21, span * .18]).astype(int)
        upper = np.ceil(selected.max(axis=0) + [span * .21, span * .22]).astype(int)
        crops.append(tuple(np.r_[np.maximum(lower, 0), np.minimum(upper, size)]))
    return crops


def measure_landmarks(projected, views, model, visible):
    observed = np.array([np.array(v.landmarks)[model.ids] * [v.width, v.height] for v in views])
    scales = np.array([eye_span(np.array(v.landmarks) * [v.width, v.height]) for v in views])
    error = np.linalg.norm(projected - observed, axis=-1) / scales[:, None]
    nasal = np.isin(model.ids, NOSE_IDS)
    stable = np.ones(error.shape, dtype=bool)
    stable[1:, 105:] = False
    usable_nose = stable.copy()
    usable_nose[:, nasal] = visible
    stable &= usable_nose

    def masked_rms(matrix, mask):
        return float(np.sqrt(np.mean([np.mean(row[keep] ** 2) for row, keep in zip(matrix, mask) if keep.any()])))

    return {"all_stable_anchors": masked_rms(error, stable), "nose": masked_rms(error[:, nasal], visible),
            "nose_by_view": [rms(row[keep]) for row, keep in zip(error[:, nasal], visible)],
            "nose_regions": {region: masked_rms(error[:, np.isin(model.ids, ids)], visible[:, np.isin(model.ids[nasal], ids)])
                           for region, ids in NOSE_REGIONS.items()}}


def common_pose_render(model, methods, frames, output):
    right = np.sign(frames[1][1][2, 0]) or 1
    degrees = [0., 45. * right, -45. * right]
    angles = torch.deg2rad(torch.tensor(degrees))
    rotations = exp_rotation(torch.stack([angles * 0, angles, angles * 0], dim=1)).numpy()
    mesh_b = np.asarray(methods["B"]["positions"])
    midpoint = (mesh_b.min(axis=0) + mesh_b.max(axis=0)) / 2
    tip_mid = anchor(mesh_b, model)[np.isin(model.ids, [168, 4, 2])].mean(axis=0)
    headers = [f"{name} ({angle:+g}°)" for name, angle in zip(VIEW_NAMES, degrees)]
    for close in (False, True):
        target = tip_mid if close else midpoint
        focal = 3.80 if close else 1.16
        rows = []
        for name, result in methods.items():
            cells = []
            for rotation in rotations:
                camera = (np.asarray(result["positions"]) - target) @ rotation.T * [1, 1, -1] + [0, 0, .41]
                size = (300, 315)
                cell, _, _ = raster(camera, project_camera(camera, focal, size), model.triangles, size)
                cells.append(cell)
            rows.append((name, cells))
        filename = "sabit-acili-burun.jpg" if close else "sabit-acili-kafa.jpg"
        board(output / filename, "Aynı perspektifte gri mesh karşılaştırması",
              "Nötr ifade, tam 0° ve ±45°. Her sütunda aynı odak, kamera uzaklığı ve ölçek.", headers, rows)


def analyze(label, args, model):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "synthetic":
        views, images, truth = synthetic_capture(model)
    else:
        views = [SimpleNamespace(**view) for view in json.loads(args.input.read_text())["views"]]
        if len(views) != 3:
            raise ValueError("Exactly three existing views are required.")
        processed = [read_photo(path, (view.width, view.height)) for path, view in zip(args.photos, views)]
        images = [Image.fromarray(np.rint(pixels * 255).astype(np.uint8)) for pixels, _ in processed]
        truth = None
    raw = []
    detection = []
    for index, (image, view) in enumerate(zip(images, views)):
        pixels = np.asarray(image, dtype=np.float32) / 255
        observation, status = exterior_path(pixels, view.landmarks, index, backdrop=pixels[0, 0] if truth is not None else None)
        detection.append(status)
        if observation is not None:
            raw.append(observation)
    a, b = load_baseline(args.baseline)(model, views), fit(model, views)
    c, c_info = fit_silhouette(model, views, b, raw)
    contour_labels = json.loads(args.manual.read_text()) if args.manual else None
    methods = {"A": a, "B": b, "C": c}
    if truth is not None:
        methods["3B referans"] = {"positions": truth.tolist()}

    base_frames = recover_frame(model, b, views)
    base_positions = np.asarray(b["positions"])
    crops = image_nose_crops(model, base_frames)
    photos = [image.crop(crop) for image, crop in zip(images, crops)]
    main_rows = [("Kaynak fotoğraf" if truth is None else "Sentetik girdi", photos)]
    overlay_rows = []
    edges = torch.from_numpy(mesh_edges(model.triangles))
    scores = {}
    depth_maps = []
    visible_ids = b["metrics"]["quality"]["noseSourceIndices"]
    visible = np.asarray(b["metrics"]["quality"]["noseVisibility"])
    old_order = [visible_ids.index(key) for key in model.ids if key in visible_ids]
    visible = visible[:, old_order]
    for name, result in methods.items():
        if name == "3B referans":
            continue
        positions = np.asarray(result["positions"])
        matches, overlays, fixed_projections = [], [], []
        for i, (image, crop, frame) in enumerate(zip(photos, crops, base_frames)):
            _, _, focal, size, _ = frame
            camera = camera_with_delta(frame, positions - base_positions)
            projection = project_camera(camera, focal, size)
            fitted = project_camera(anchor(camera, model), focal, size)
            fixed_projections.append(fitted)
            display, depth, _ = raster(camera, projection, model.triangles, size, crop)
            matches.append(display)
            if name == "B":
                depth_maps.append(depth)
            mask = Image.fromarray((np.isfinite(depth) * 137).astype(np.uint8))
            overlay = Image.composite(display, image, mask)
            observed_points = np.asarray(views[i].landmarks) * size
            used = np.isin(model.ids, NOSE_IDS)
            draw_points(overlay, observed_points[model.ids[used]][visible[i]], crop, "#59e7cd", 2)
            draw_points(overlay, fitted[used][visible[i]], crop, "#ffbf75", 2)
            if contour_labels is not None and i == 2:
                scan = torch.tensor(contour_labels, dtype=torch.float32)
                fitted_outline = outline_at_rows(torch.from_numpy(projection).float(), edges, scan[:, 1], args.manual_side)
                draw_trace(overlay, contour_labels, crop, "#00e5c1")
                draw_trace(overlay, fitted_outline.numpy(), crop, "#ff9c56")
            overlays.append(overlay)
        main_rows.append((name, matches))
        overlay_rows.append((name, overlays))
        own_projections = []
        for frame in recover_frame(model, result, views):
            xyz, _, focal, size, _ = frame
            own_projections.append(project_camera(anchor(xyz, model), focal, size))
        scores[name] = {"common_b_cameras": measure_landmarks(fixed_projections, views, model, visible),
                        "method_fitted_cameras": measure_landmarks(own_projections, views, model, visible)}
        if contour_labels is not None:
            common_projected = []
            for frame in base_frames:
                _, _, focal, size, _ = frame
                camera = camera_with_delta(frame, positions - base_positions)
                common_projected.append(np.column_stack((project_camera(camera, focal, size) / size, camera[:, 2])).tolist())
            scores[name]["held_out_contour_own_px"] = contour_metrics(result, views, contour_labels, edges, 2, args.manual_side)
            scores[name]["held_out_contour_common_px"] = contour_metrics({"views": common_projected}, views,
                                                                          contour_labels, edges, 2, args.manual_side)
        a3 = anchor(positions, model)
        ids = {key: np.flatnonzero(model.ids == key)[0] for key in NOSE_IDS}
        scores[name]["neutral_morphometry"] = {
            "tip_z_minus_subnasale_model_units": float(a3[ids[4], 2] - a3[ids[2], 2]),
            "tip_z_minus_bridge_model_units": float(a3[ids[4], 2] - a3[ids[168], 2]),
            "outer_ala_width_x_model_units": float(abs(a3[ids[129], 0] - a3[ids[358], 0])),
        }
        if truth is not None:
            anchor_delta = anchor(positions-truth, model)
            scores[name]["synthetic_3d"] = {
                "nose_anchor_rms": rms(np.linalg.norm(anchor_delta[np.isin(model.ids, NOSE_IDS)], axis=1)),
                "nose_anchor_depth_rms": rms(anchor_delta[np.isin(model.ids, NOSE_IDS), 2]),
                "full_mesh_rms": rms(np.linalg.norm(positions-truth, axis=1)),
                "regions": {r: rms(np.linalg.norm(anchor_delta[np.isin(model.ids, ids)], axis=1))
                            for r, ids in NOSE_REGIONS.items()},
            }

    diagnostic = camera_diagnostics(model, base_frames, b, views)
    headers = [f"{name} ({frame['recovered_yaw_deg']:+.1f}°)" for name, frame in zip(VIEW_NAMES, diagnostic["views"])]
    board(output / "kaynak-kamera.jpg", f"{label} · Kaynak fotoğraf ve eşlenmiş gri mesh",
          "A, B ve C için B’nin kamera, ölçek, ifade ve piksel kadrajı sabit.", headers, main_rows, (302, 265))
    board(output / "izdusum.jpg", f"{label} · Kaynak fotoğrafta burun izdüşümü",
          "Turkuaz fotoğraf gözlemi, turuncu mesh. Yalnız güven maskesindeki landmark’lar.", headers, overlay_rows, (302, 265))
    common_pose_render(model, methods, base_frames, output)
    candidates, regions, visibility, normals = visible_nasal_vertices(model, base_positions, base_frames, depth_maps, crops)
    visible_summary = {region: {"model_vertices": int((regions == region).sum()),
                                "visible_per_view": visibility[:, regions == region].sum(axis=1).tolist(),
                                "visible_in_two_or_more": int(((regions == region) & (visibility.sum(axis=0) >= 2)).sum())}
                       for region in NOSE_REGIONS}
    outside = nasal_window(model.template.numpy()) == 0
    c_info["off_nose_max_model_units"] = float(np.linalg.norm(np.asarray(c["positions"]) - base_positions, axis=1)[outside].max())
    c_info["identical_triangle_indices"] = np.array_equal(c["triangles"], b["triangles"])
    patch_trial = dense_patch_trial(base_frames, images, candidates, regions, visibility, normals,
                                    truth - base_positions if truth is not None else None)
    scores = {"camera": diagnostic, "scores": scores, "c_method": c_info, "contour_detection": detection,
              "visible_nasal_vertices": visible_summary, "shape_basis": shape_observability(model),
              "dense_patch_trial": patch_trial,
              "photo_metadata": [meta for _, meta in processed] if truth is None else None,
              "synthetic_truth_yaw_deg": [0, 45, -45] if truth is not None else None}
    (output / "olcumler.json").write_text(json.dumps(scores, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["real", "synthetic"], required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--model", type=Path, default=Path("backend/models/flame-2023-open.npz"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--photos", nargs=3, type=Path)
    parser.add_argument("--manual", type=Path)
    parser.add_argument("--manual-side", type=int, default=1, choices=[-1, 1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "real" and (not args.input or not args.photos):
        parser.error("Real mode requires the existing three photos and their landmark JSON.")
    torch.set_num_threads(2)
    analyze(args.label, args, FlameModel.load(args.model))


if __name__ == "__main__":
    main()
