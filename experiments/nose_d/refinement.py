"""Fixed-camera local normal displacement on the existing FLAME topology."""

import numpy as np
import torch

from backend.flame import NOSE, weighted_mean
from experiments.nose_45.render import vertex_normals
from experiments.nose_silhouette.observations import eye_span
from experiments.nose_silhouette.refine import (
    build_result, intersecting_pairs, landmark_pixels, mesh_edges, nasal_window,
    outline_at_rows, project_delta, select_cues, symmetric_contour_mse, valid_mesh,
)


def refine_nose(model, views, initial, frames, outlines, matches, displacement_limit=.006):
    positions = np.asarray(initial["positions"])
    window = nasal_window(model.template.numpy())
    triangles = model.triangles
    edges = mesh_edges(triangles)
    image = np.array([np.asarray(v.landmarks) * [v.width, v.height] for v in views])
    focal_frames = [(torch.as_tensor(base, dtype=torch.float32), torch.as_tensor(rotation, dtype=torch.float32), focal, size, error)
                    for base, rotation, focal, size, error in frames]
    zero = torch.zeros_like(model.template)
    projected, _ = project_delta(zero, focal_frames)
    cues, rejected = select_cues(outlines, projected, edges, window, image)
    nasal = np.isin(model.ids, NOSE)
    span = torch.tensor([eye_span(i) for i in image], dtype=torch.float32)
    target = torch.tensor(image[:, model.ids], dtype=torch.float32)
    common_visibility = initial["metrics"]["quality"]["noseVisibility"]
    weights = torch.ones(target.shape[:2])
    weights[:, nasal] = 2.6 * torch.as_tensor(common_visibility)
    weights[1:, 105:] = 0
    weights[1:, model.ids == 152] = .45
    region_density = len({m.region for m in matches})
    use_dense = len(matches) >= 4 and region_density >= 2
    active_mask = window > 0
    affected = edges[active_mask[edges].any(axis=1)]
    sources = torch.from_numpy(affected.ravel())
    neighbors = torch.from_numpy(affected[:, ::-1].copy().ravel())
    degrees = torch.bincount(sources, minlength=len(positions)).clamp_min(1)[:, None]
    ids = torch.from_numpy(np.flatnonzero(active_mask))
    normals = torch.tensor(vertex_normals(positions, triangles), dtype=torch.float32)
    parameter = torch.nn.Parameter(torch.zeros(len(ids), dtype=torch.float32))
    limit = torch.from_numpy(window[active_mask]).float() * displacement_limit
    vertices = torch.tensor([item.vertex for item in matches], dtype=torch.long)
    expected = torch.tensor([item.normal_offset for item in matches], dtype=torch.float32)
    reliability = torch.tensor([item.confidence for item in matches], dtype=torch.float32)

    def objective(delta):
        landmark_error = (landmark_pixels(focal_frames, delta, model) - target) / span[:, None, None]
        vector_squared = landmark_error.square().sum(-1)
        lm = weighted_mean(.035**2 * ((1 + vector_squared/.035**2).sqrt()-1), weights).mean()
        nasal_rms = weighted_mean(vector_squared[:, nasal], weights[:, nasal]).sqrt()
        if cues:
            pixels, _ = project_delta(delta, focal_frames)
            contours = [symmetric_contour_mse(outline_at_rows(pixels[cue.view], indices, points[:, 1], cue.side) / scale,
                                              points / scale)
                        for cue, points, indices, scale, _ in cues]
            sil = torch.stack(contours).mean()
        else:
            sil = delta.new_zeros(())
        dense = delta.new_zeros(())
        if use_dense:
            error = ((delta[vertices] * normals[vertices]).sum(-1) - expected) / .09
            l1 = .022**2 * ((1 + (error/.022).square()).sqrt()-1)
            dense = (l1 * reliability).sum() / reliability.sum()
        accumulated = torch.zeros_like(delta).index_add(0, sources, delta[neighbors])
        lap = ((delta - accumulated / degrees)[ids] / .09).square().sum(1).mean()
        size = (delta[ids] / .09).square().sum(1).mean()
        # A single exterior contour can support silhouette only. Downweight it when correspondences
        # do not corroborate that shape, and penalize poorly observed displacements.
        contour_weight = .74 if len(cues) >= 2 else .30
        score = lm + contour_weight * sil + 2.2 * dense + 14 * lap + .92 * size
        return score, nasal_rms, sil, dense

    def displacement():
        return zero.index_copy(0, ids, normals[ids] * (parameter.tanh() * limit)[:, None])

    info = {"used_contour_views": [cue.view for cue, *_ in cues], "rejected_contours": rejected,
            "accepted_match_count": len(matches), "used_match_count": len(matches) if use_dense else 0,
            "dense_gate": "used" if use_dense else "insufficient count or regional support",
            "geometry_checks": None, "max_displacement": 0.0, "adopted": False}
    with torch.no_grad():
        best, baseline_rms, base_sil, base_dense = objective(zero)
    info["objective_before"] = float(best)
    info["objective_after"] = float(best)
    info["contour_term_before"] = float(base_sil)
    info["dense_term_before"] = float(base_dense)
    best_delta = zero
    # With neither accepted evidence type, preserve the shape and retain the independently estimated cameras.
    if not cues and not use_dense:
        return build_result(model, initial, zero, focal_frames), info

    optimizer = torch.optim.Adam([parameter], lr=.044)
    for _ in range(115):
        optimizer.zero_grad()
        loss, *_ = objective(displacement())
        loss.backward()
        optimizer.step()
    original_crossings = intersecting_pairs(positions, triangles, active_mask)
    with torch.no_grad():
        result = displacement()
        for fraction in (1.0, .70, .45, .25):
            candidate = result * fraction
            score, nasal_rms, contour_loss, dense_loss = objective(candidate)
            if not torch.isfinite(score) or score >= best or (nasal_rms > baseline_rms + .009).any():
                continue
            checks = valid_mesh(positions, positions + candidate.numpy(), triangles, active_mask, original_crossings)
            if checks["new_crossings"] or checks["flipped_or_degenerate"]:
                continue
            best = score
            best_delta = candidate
            info.update(adopted=True, geometry_checks=checks, objective_after=float(score),
                        contour_term_after=float(contour_loss), dense_term_after=float(dense_loss))
    result = build_result(model, initial, best_delta, focal_frames)
    info["max_displacement"] = float(best_delta.norm(dim=1).max())
    info["off_nose_delta_max"] = float(best_delta[~active_mask].norm(dim=1).max())
    info["identical_vertex_count"] = len(result["positions"]) == len(positions)
    info["identical_triangle_indices"] = np.array_equal(initial["triangles"], result["triangles"])
    return result, info
