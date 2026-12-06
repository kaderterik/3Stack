"""Fixed-camera dense UV and canonical normal ablations on a compact FLAME nose."""

import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
import torch
from torch.nn import functional as F

from backend.flame import NOSE
from experiments.nose_45.analysis import regional_vertices
from experiments.nose_45.render import project_camera, raster, vertex_normals
from experiments.nose_silhouette.observations import eye_span
from experiments.nose_silhouette.refine import (
    build_result, intersecting_pairs, landmark_pixels, mesh_edges, nasal_window, outline_at_rows,
    project_delta, select_cues, symmetric_contour_mse, valid_mesh,
)

SIZE = 512


def read_maps(case):
    rows = []
    for i in range(3):
        with np.load(case / f"uv_map-{i}.npz", allow_pickle=False) as uv, np.load(
            case / f"normals-{i}.npz", allow_pickle=False
        ) as normals:
            rows.append((uv["values"], uv["disagreement"], normals["values"], normals["disagreement"],
                         np.asarray(Image.open(case / f"mask-{i}.png")) > 0))
    return rows


def normalize_xy(points, box):
    return (points - box[:2]) / (box[2] - box[0]) * SIZE


def projected_visible(camera, focal, size, triangles, vertices, base_normals, rotation, box, mask):
    pix = normalize_xy(project_camera(camera, focal, size), box)
    _, zbuffer, _ = raster(camera, pix, triangles, (SIZE, SIZE), draw=False)
    integer = np.clip(np.floor(pix[vertices]).astype(int), 0, SIZE-1)
    x, y = integer.T
    depths = camera[vertices, 2]
    nearest_depth = zbuffer[y, x]
    cos = (base_normals[vertices] @ rotation)[:, 2]
    uv_pix = pix[vertices]
    inside = ((uv_pix >= 1) & (uv_pix < SIZE - 1)).all(axis=1)
    visible = inside & mask[y, x] & np.isfinite(nearest_depth) & (depths - nearest_depth < .0018) & (cos > .20)
    return pix, visible, cos.clip(0, 1)


def balanced(weights, regions):
    result = weights.copy()
    for label in np.unique(regions):
        selected = regions == label
        result[selected] /= result[selected].sum().clip(1e-8)
    return torch.tensor(result / result.sum().clip(1e-8), dtype=torch.float32)


def select_observations(model, initial, frames, maps, boxes, uv_coords, valid_indices):
    positions = np.asarray(initial["positions"])
    nodes, region = regional_vertices(model)
    eligible = np.isin(nodes, valid_indices)
    normals_world = vertex_normals(positions, model.triangles)
    uv_rows, normal_rows, summary = [], [], []
    for index, ((camera, rotation, focal, size, _), box, maps_row) in enumerate(zip(frames, boxes, maps)):
        uv_map, uv_flip, nm_map, nm_flip, mask = maps_row
        pix, visible, cos = projected_visible(camera, focal, size, model.triangles, nodes, normals_world, rotation, box, mask)
        xx, yy = np.clip(pix[nodes].astype(int), 0, SIZE-1).T
        prior = normals_world[nodes]
        prior_dot = (prior * nm_map[yy, xx]).sum(axis=1)
        n_ok = visible & (prior_dot > .25) & (nm_flip[yy, xx] < .82)
        n_weight = cos[n_ok] * np.exp(-nm_flip[yy[n_ok], xx[n_ok]] / .5)
        crop_y, crop_x = np.mgrid[:SIZE, :SIZE]
        lo, hi = pix[nodes].min(axis=0) - 24, pix[nodes].max(axis=0) + 24
        keep = (mask & (uv_flip < .065) &
                (crop_x >= lo[0]) & (crop_y >= lo[1]) & (crop_x < hi[0]) & (crop_y < hi[1]))
        sample_xy = np.column_stack((crop_x[keep], crop_y[keep])) + .5
        if len(sample_xy) == 0:
            raise ValueError(f"Empty nasal UV search region in view {index}")
        predicted_uv = uv_map[keep]
        distances, neighbors = cKDTree(predicted_uv).query(uv_coords[nodes], k=min(8, len(sample_xy)))
        distances, neighbors = [entry.reshape(len(nodes), -1) for entry in (distances, neighbors)]
        adjacent = sample_xy[neighbors]
        pixel_error = np.linalg.norm(adjacent - pix[nodes, None], axis=-1)
        score = distances / .015 + pixel_error / 24
        best = score.argmin(axis=1)
        row = np.arange(len(nodes))
        uv_dist = distances[row, best]
        nearest = neighbors[row, best]
        match = adjacent[row, best]
        reverse = valid_indices[cKDTree(uv_coords[valid_indices]).query(predicted_uv[nearest])[1]]
        reciprocal = np.linalg.norm(positions[nodes] - positions[reverse], axis=1) < .006
        uv_ok = visible & eligible & reciprocal & (uv_dist < .018) & (pixel_error[row, best] < 30)
        uv_weight = (cos[uv_ok] * np.exp(-uv_dist[uv_ok] / .008) *
                     np.exp(-uv_flip[keep][nearest[uv_ok]] / .045))
        uv_rows.append((torch.as_tensor(nodes[uv_ok]), torch.as_tensor(match[uv_ok], dtype=torch.float32),
                        balanced(uv_weight, region[uv_ok])))
        normal_rows.append((torch.as_tensor(nodes[n_ok]), torch.as_tensor(nm_map).permute(2, 0, 1)[None],
                            balanced(n_weight, region[n_ok])))
        view_stats = {}
        for label in np.unique(region):
            zone = region == label
            observed = zone & n_ok
            view_stats[str(label)] = {
                "visible": int((zone & visible).sum()), "uv": int((zone & uv_ok).sum()),
                "normal": int(observed.sum()),
                "initial_normal_median_deg": float(np.degrees(np.arccos(np.median(prior_dot[observed]).clip(-1, 1))))
                if observed.any() else None,
            }
        summary.append(view_stats)
    return uv_rows, normal_rows, summary


def canonical_vertex_normals(points, triangles, active_faces):
    faces = triangles[active_faces]
    a, b, c = points[faces].unbind(dim=1)
    values = torch.linalg.cross(b-a, c-a)
    accumulated = points.new_zeros(points.shape).index_add(0, faces.flatten(), values.repeat_interleave(3, dim=0))
    return F.normalize(accumulated, dim=-1, eps=1e-10)


def dorsal_constraints(model, positions, frames, boxes, uv_rows, normal_rows):
    """Keep signed normal changes along the visible dorsum when two views agree."""
    canonical = model.template.numpy()
    center = np.median(canonical[np.abs(canonical[:, 0]) < .004, 0])
    nose = nasal_window(canonical)
    selected = (nose > .40) & (np.abs(canonical[:, 0] - center) < .009)
    edges = mesh_edges(model.triangles)
    steps = canonical[edges[:, 1]] - canonical[edges[:, 0]]
    nodes, labels = regional_vertices(model)
    region_names = np.full(len(canonical), "", dtype="<U8")
    region_names[nodes] = labels
    upper = np.isin(region_names, ("bridge", "dorsum"))
    along = (np.abs(steps[:, 1]) > .0009) & (np.abs(steps[:, 0]) < .85 * np.abs(steps[:, 1]))
    edges = edges[selected[edges].all(axis=1) & upper[edges].any(axis=1) & along]
    normals = vertex_normals(positions, model.triangles)
    evidence = [[] for _ in edges]
    for (ids, matched, _), (visible, field, _), frame, box in zip(uv_rows, normal_rows, frames, boxes):
        # Use the UV correspondence to establish material location. Leave
        # edges with a missing endpoint unobserved in that view.
        supported = np.intersect1d(ids.numpy(), visible.numpy())
        good = np.isin(edges, supported).all(axis=1)
        endpoints = np.full((len(canonical), 2), np.nan)
        endpoints[ids.numpy()] = matched.numpy()
        actual = normalize_xy(project_camera(frame[0], frame[2], frame[3]), box)
        drift = np.linalg.norm(endpoints - actual, axis=1)
        good &= (drift[edges] < 18).all(axis=1)
        values = field[0].numpy()
        for row in np.flatnonzero(good):
            pair = edges[row]
            x, y = np.clip(endpoints[pair].astype(int), 0, SIZE-1).T
            n = values[:, y, x].T
            if ((n * normals[pair]).sum(axis=1) > .40).all():
                evidence[row].append(n[1] - n[0])
    accepted_edges, targets = [], []
    for edge, values in zip(edges, evidence):
        if len(values) < 2:
            continue
        values = np.asarray(values)
        target = np.median(values, axis=0)
        if (np.linalg.norm(values-target, axis=1) < .16).all():
            accepted_edges.append(edge)
            targets.append(target)
    return torch.tensor(np.array(accepted_edges, dtype=np.int64).reshape(-1, 2)), torch.tensor(
        np.array(targets, dtype=np.float32).reshape(-1, 3)
    )


def refine(model, views, initial, frames, outlines, boxes, uv_rows, norm_rows, mode):
    positions = np.asarray(initial["positions"], dtype=np.float32)
    triangles = model.triangles
    window = nasal_window(model.template.numpy())
    active = window > 0
    ids = torch.from_numpy(np.flatnonzero(active))
    base = torch.from_numpy(positions)
    zero = torch.zeros_like(base)
    direction = torch.tensor(vertex_normals(positions, triangles), dtype=torch.float32)[ids]
    limit = torch.tensor(window[active] * .009, dtype=torch.float32)
    torch_frames = [(torch.tensor(p, dtype=torch.float32), torch.tensor(rot, dtype=torch.float32), f, size, error)
                    for p, rot, f, size, error in frames]
    edges = mesh_edges(triangles)
    boundary_edges = edges[active[edges].any(axis=1)]
    sources = torch.from_numpy(boundary_edges.ravel())
    neighbors = torch.from_numpy(boundary_edges[:, ::-1].copy().ravel())
    degree = torch.bincount(sources, minlength=len(base)).clamp_min(1)[:, None]
    faces = torch.from_numpy(triangles)
    normal_faces = active[triangles].any(axis=1)
    image = np.asarray([np.asarray(v.landmarks) * [v.width, v.height] for v in views])
    target = torch.tensor(image[:, model.ids], dtype=torch.float32)
    spans = torch.tensor([eye_span(row) for row in image], dtype=torch.float32)
    first_pixels, _ = project_delta(zero, torch_frames)
    cues, rejected = select_cues(outlines, first_pixels, edges, window, image)
    nasal = np.isin(model.ids, NOSE)
    visibility = torch.as_tensor(initial["metrics"]["quality"]["noseVisibility"], dtype=torch.float32)
    weights = visibility / visibility.sum(dim=1, keepdim=True).clamp_min(1)
    corners = torch.tensor([box[:2] for box in boxes], dtype=torch.float32)
    crop_scales = torch.tensor([SIZE / (box[2]-box[0]) for box in boxes], dtype=torch.float32)
    uv_supported = sum(bool(len(row[0])) for row in uv_rows) >= 2
    norm_supported = sum(bool(len(row[0])) for row in norm_rows) >= 2
    has_curve = mode.endswith("+curve")
    curve_edges, curve_target = dorsal_constraints(model, positions, frames, boxes, uv_rows, norm_rows) if has_curve else (
        torch.empty((0, 2), dtype=torch.long), torch.empty((0, 3))
    )

    def robust_squared(value, scale):
        return scale**2 * (torch.sqrt(1 + value / scale**2) - 1)

    def compute(delta):
        landmarks = landmark_pixels(torch_frames, delta, model)
        errors = ((landmarks[:, nasal] - target[:, nasal]) / spans[:, None, None]).square().sum(-1)
        rms = (errors * weights).sum(dim=1).sqrt()
        landmark_loss = (robust_squared(errors, .035)*weights).sum(dim=1).mean()
        pixels, _ = project_delta(delta, torch_frames)
        crop_pix = (pixels - corners[:, None]) * crop_scales[:, None, None]
        uv_terms = [((robust_squared((crop_pix[i, sample_ids] - target_xy).square().sum(1) / 100**2, .12)) * weight).sum()
                    for i, (sample_ids, target_xy, weight) in enumerate(uv_rows) if len(sample_ids)]
        uv_loss = torch.stack(uv_terms).mean() if uv_terms else delta.new_zeros(())
        normal_loss = delta.new_zeros(())
        curvature_loss = delta.new_zeros(())
        if "normal" in mode and norm_supported:
            mesh_normals = canonical_vertex_normals(base+delta, faces, normal_faces)
            terms = []
            for i, (sample_ids, field, weight) in enumerate(norm_rows):
                if len(sample_ids) == 0:
                    continue
                grid = (crop_pix[i, sample_ids] / SIZE * 2 - 1).view(1, 1, -1, 2)
                sampled = F.grid_sample(field, grid, mode="bilinear", padding_mode="border", align_corners=False)
                sampled = F.normalize(sampled[0, :, 0].T, dim=-1)
                error = (sampled - mesh_normals[sample_ids]).square().sum(dim=1)
                terms.append((robust_squared(error, .36) * weight).sum())
            normal_loss = torch.stack(terms).mean()
            if len(curve_edges):
                changes = mesh_normals[curve_edges[:, 1]] - mesh_normals[curve_edges[:, 0]]
                curvature_loss = robust_squared((changes-curve_target).square().sum(1), .15).mean()
        contour = [symmetric_contour_mse(outline_at_rows(pixels[cue.view], indices, xy[:, 1], cue.side) / span,
                                         xy / span)
                   for cue, xy, indices, span, _ in cues]
        silhouette = torch.stack(contour).mean() if contour else delta.new_zeros(())
        average = torch.zeros_like(delta).index_add(0, sources, delta[neighbors]) / degree
        # Laplacian applies to the displacement only. The neutral dorsum is not smoothed.
        laplacian = ((delta-average)[ids] / .09).square().sum(dim=1).mean()
        magnitude = (delta[ids] / .09).square().sum(dim=1).mean()
        score = landmark_loss + .60 * silhouette + 7 * laplacian + .32 * magnitude
        if "uv" in mode and uv_supported:
            score = score + .12 * uv_loss
        if "normal" in mode and norm_supported:
            score = score + .010 * normal_loss
        score = score + .024 * curvature_loss
        return score, rms, (landmark_loss, uv_loss, normal_loss, silhouette, laplacian, magnitude, curvature_loss)

    parameter = torch.nn.Parameter(torch.zeros(len(ids)))
    optimizer = torch.optim.Adam([parameter], lr=.055)
    def offset():
        return zero.index_copy(0, ids, direction * (limit * parameter.tanh())[:, None])

    with torch.no_grad():
        base_score, baseline_rms, initial_terms = compute(zero)
    best_delta = zero
    best_score = float(base_score)
    selected = None
    end_terms = initial_terms
    if mode == "control" or ("uv" in mode and uv_supported) or ("normal" in mode and norm_supported):
        for _ in range(100):
            optimizer.zero_grad()
            loss, _, _ = compute(offset())
            loss.backward()
            optimizer.step()
        crossings = intersecting_pairs(positions, triangles, active)
        with torch.no_grad():
            predicted = offset()
            for factor in (1., .75, .5, .25):
                delta = predicted * factor
                score, rms, terms = compute(delta)
                if not torch.isfinite(score) or score >= best_score or (rms > baseline_rms+.01).any():
                    continue
                checks = valid_mesh(positions, positions+delta.numpy(), triangles, active, crossings)
                if checks["flipped_or_degenerate"] or checks["new_crossings"]:
                    continue
                best_delta, best_score, end_terms = delta, float(score), terms
                selected = checks
    labels = ("landmark", "uv", "normal", "contour", "laplacian", "magnitude", "dorsal_normal_change")
    info = {"adopted_on_fit_checks": selected is not None, "mesh": selected,
            "max_displacement": float(best_delta.norm(dim=1).max()), "off_nose_max": float(best_delta[~active].abs().max()),
            "uv_supported": uv_supported, "normal_supported": norm_supported,
            "dorsal_edges_with_two_view_consensus": len(curve_edges),
            "accepted_contour_views": [cue.view for cue, *_ in cues], "rejected_contours": rejected,
            "objective_before": float(base_score), "objective_after": best_score,
            "terms_before": dict(zip(labels, map(float, initial_terms))),
            "terms_after": dict(zip(labels, map(float, end_terms)))}
    return build_result(model, initial, best_delta, torch_frames), info
