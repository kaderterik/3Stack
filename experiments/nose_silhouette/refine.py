"""CPU only contour fitting on the existing FLAME topology."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
import torch

from backend.flame import NOSE, weighted_mean
from .observations import eye_span


def mesh_edges(triangles):
    pairs = np.stack((triangles, np.roll(triangles, -1, axis=1)), axis=-1)
    return np.unique(np.sort(pairs.reshape(-1, 2), axis=1), axis=0)


def nasal_window(template):
    # Compact support, with a wider guard band around the core nose.
    def ramp(distance):
        u = np.clip(distance, 0, 1)
        return u**2 * (3 - 2*u)
    x, y, z = template.T
    return ramp((.028 - abs(x)) / .008) * ramp((y + .034) / .011) * ramp((.031 - y) / .009) * ramp((z - .039) / .013)


def recover_frame(model, result, views):
    """Recover head-to-camera rotation for local perturbations from the saved fit.

    Saved per-vertex projective depth is sufficient to recover camera-space XYZ.
    Alternating a rigid fit and a linear expression fit avoids approximating yaw
    with the raw MediaPipe rotation. Base projection is retained exactly.
    """
    head = np.asarray(result["positions"])
    expression = model.expression.numpy().astype(np.float64)
    matrix = expression.reshape(-1, expression.shape[-1])
    gram = matrix.T @ matrix
    solve = cho_factor(gram + np.eye(len(gram)) * np.trace(gram) * 1e-11)
    projection = np.asarray(result["views"])
    records = []
    for v, (samples, focal, distance) in enumerate(zip(projection, result["metrics"]["focal"], result["metrics"]["distance"])):
        w, h = views[v].width, views[v].height
        uv = (samples[:, :2] - .5) * [1, -h/w]
        depth = samples[:, 2]
        cam = np.column_stack((uv * depth[:, None] / focal, distance - depth))
        adjusted = head.copy()
        for _ in range(7):
            a, b = adjusted - adjusted.mean(0), cam - cam.mean(0)
            u, _, vh = np.linalg.svd(a.T @ b)
            rotation = u @ np.diag([1, 1, np.linalg.det(u @ vh)]) @ vh
            shift = cam.mean(0) - adjusted.mean(0) @ rotation
            residual = (cam - shift) @ rotation.T - head
            coeff = cho_solve(solve, matrix.T @ residual.reshape(-1))
            adjusted = head + (matrix @ coeff).reshape(head.shape)
        reconstructed = adjusted @ rotation + shift
        rotation_error = float(np.sqrt(np.mean(np.square(reconstructed - cam).sum(axis=1))))
        if rotation_error > .0005:
            raise ValueError(f"Camera recovery failed for view {v}: {rotation_error}")
        # Direct camera coordinates include the original image-plane shift with depth sign flipped.
        camera_xyz = np.column_stack((cam[:, :2], depth))
        records.append((camera_xyz, rotation, float(focal), (w, h), rotation_error))
    return records


def project_delta(delta, frames):
    pixels = []
    projected = []
    for base, rotate, focal, size, _ in frames:
        w, h = size
        transformed = base + (delta @ rotate) * delta.new_tensor([1, 1, -1])
        depth = transformed[:, 2].clamp_min(.08)
        xy = transformed[:, :2] * focal / depth[:, None]
        xy = xy * delta.new_tensor([w, -w]) + delta.new_tensor([w*.5, h*.5])
        pixels.append(xy)
        projected.append(torch.column_stack((xy / delta.new_tensor(size), depth)))
    return torch.stack(pixels), torch.stack(projected)


def outline_at_rows(projected, edges, rows, side):
    start, finish = projected[edges].unbind(1)
    y0, y1 = start[:, 1], finish[:, 1]
    span = y1 - y0
    usable = ((torch.minimum(y0, y1) <= rows[:, None]) & (rows[:, None] <= torch.maximum(y0, y1))
              & (span.abs() > 1e-5))
    ratio = ((rows[:, None] - y0) / torch.where(span.abs() > 1e-5, span, 1)).clamp(0, 1)
    x = start[:, 0] + ratio * (finish[:, 0] - start[:, 0])
    extreme = torch.where(usable, x * side, -1e6).amax(1) * side
    return torch.column_stack((extreme, rows))


def symmetric_contour_mse(a, b):
    ds = torch.cdist(a, b).square()
    return (ds.amin(0).mean() + ds.amin(1).mean()) / 2


def symmetric_contour_rms(a, b):
    return symmetric_contour_mse(a, b).sqrt()


def select_cues(raw, original, edges, window, images):
    """Reject contours whose projected nasal surface is far inside the head's outline."""
    nasal_edges = edges[(window[edges] > 0).any(axis=1)]
    used = []
    rejected = {}
    for sample in raw:
        row = torch.tensor(sample.points[:, 1], dtype=torch.float32)
        side = sample.side
        view = sample.view
        nasal = outline_at_rows(original[view], torch.from_numpy(nasal_edges), row, side)[:, 0]
        complete = outline_at_rows(original[view], torch.from_numpy(edges), row, side)[:, 0]
        points = torch.tensor(sample.points, dtype=torch.float32)
        scale = eye_span(images[view])
        # Require plausible nasal ownership and allow a limited initial contour error.
        # A cheek or hair edge may be a real image edge but is not a valid nasal observation.
        supported = ((complete - nasal).abs() <= .046 * scale) & ((nasal - points[:, 0]).abs() <= .17 * scale)
        keep = np.flatnonzero(supported.numpy())
        if keep.size < 7:
            rejected[view] = f"nasal ownership insufficient ({keep.size}/{len(row)})"
            continue
        keep = max(np.split(keep, np.where(np.diff(keep) > 3)[0] + 1), key=len)
        if len(keep) < 7:
            rejected[view] = "no coherent nasal silhouette segment"
            continue
        points = points[keep]
        used.append((sample, points, torch.from_numpy(nasal_edges), float(scale), [sample.regions[i] for i in keep]))
    return used, rejected


def intersecting_pairs(vertices, triangles, motion):
    """Detect proper non-adjacent triangle crossings near the displaced area."""
    triangles_xyz = vertices[triangles]
    mid = triangles_xyz.mean(axis=1)
    radius = np.linalg.norm(triangles_xyz - mid[:, None], axis=-1).max(axis=1)
    affected = np.flatnonzero(motion[triangles].any(axis=1))
    low, high = triangles_xyz.min(axis=1), triangles_xyz.max(axis=1)
    tree = cKDTree(mid)

    def crosses(source, target):
        direction = np.roll(source, -1, axis=1) - source
        e1 = (target[:, 1] - target[:, 0])[:, None]
        e2 = (target[:, 2] - target[:, 0])[:, None]
        p = np.cross(direction, e2)
        det = (e1 * p).sum(axis=-1)
        safe = np.where(np.abs(det) > 1e-13, det, 1)
        s = source - target[:, :1]
        u = (s * p).sum(axis=-1) / safe
        q = np.cross(s, e1)
        v = (direction * q).sum(axis=-1) / safe
        t = (e2 * q).sum(axis=-1) / safe
        return ((np.abs(det) > 1e-13) & (u > 1e-6) & (v > 1e-6) & (u+v < 1-1e-6)
                & (t > 1e-6) & (t < 1-1e-6)).any(axis=1)

    hit = set()
    for start in range(0, len(affected), 128):
        current = affected[start:start+128]
        neighbors = tree.query_ball_point(mid[current], radius[current] + radius.max())
        first = np.repeat(current, [len(row) for row in neighbors])
        second = np.concatenate(neighbors)
        overlaps = ((high[first] >= low[second]) & (high[second] >= low[first])).all(axis=1)
        first, second = first[overlaps], second[overlaps]
        distinct = ~(triangles[first, :, None] == triangles[second, None, :]).any(axis=(1, 2))
        first, second = first[distinct], second[distinct]
        a, b = triangles_xyz[first], triangles_xyz[second]
        collisions = crosses(a, b) | crosses(b, a)
        hit.update(tuple(sorted(pair)) for pair in zip(first[collisions], second[collisions]))
    return hit


def valid_mesh(base, candidate, triangles, moved, original_crossings):
    a, b = base[triangles], candidate[triangles]
    n0, n1 = [np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) for t in (a, b)]
    changed = moved[triangles].any(axis=1)
    orientation = np.sum(n0[changed] * n1[changed], axis=1) / np.sum(n0[changed]**2, axis=1).clip(1e-20)
    bad_orientation = int(np.sum(orientation < .18))
    added = intersecting_pairs(candidate, triangles, moved) - original_crossings
    return {"flipped_or_degenerate": bad_orientation, "new_crossings": len(added),
            "existing_crossings": len(original_crossings)}


def fit_silhouette(model, views, initial, raw_outlines):
    edges = mesh_edges(model.triangles)
    window = nasal_window(model.template.numpy())
    image = np.asarray([np.asarray(v.landmarks) * [v.width, v.height] for v in views])
    frames_np = recover_frame(model, initial, views)
    frames = [(torch.tensor(base, dtype=torch.float32), torch.tensor(r, dtype=torch.float32), f, size, err)
              for base,r,f,size,err in frames_np]
    zero = torch.zeros_like(model.template)
    original, _ = project_delta(zero, frames)
    cues, rejected = select_cues(raw_outlines, original, edges, window, image)
    base_nose = np.isin(model.ids, NOSE)
    info = {"used_views": [c[0].view for c in cues], "rejected": rejected,
            "camera_recovery_rms": [f[-1] for f in frames_np], "refinement": "none",
            "used_points": [p.tolist() for _, p, _, _, _ in cues],
            "used_regions": [regions for _, _, _, _, regions in cues]}
    if not cues:
        return initial, info
    span = torch.tensor([eye_span(row) for row in image], dtype=torch.float32)
    target = torch.tensor(image[:, model.ids], dtype=torch.float32)
    weights = torch.ones((len(views), len(model.ids)))
    weights[:, base_nose] = 2.6  # Preserve the existing landmark weight.
    weights[1:, 105:] = 0
    weights[1:, model.ids == 152] = .45
    nasal_visible = initial["metrics"]["quality"]["noseVisibility"]
    weights[:, base_nose] *= torch.tensor(nasal_visible)
    head = np.asarray(initial["positions"])
    face_anchor = torch.from_numpy(~base_nose)
    lmk0 = landmark_pixels(frames, zero, model)
    face0 = weighted_mean(((lmk0-target)/span[:,None,None]).square().sum(-1), weights * face_anchor).sqrt()

    def losses(delta):
        landmarks = landmark_pixels(frames, delta, model)
        residual = (landmarks - target) / span[:, None, None]
        squared = residual.square().sum(-1)
        landmark = weighted_mean(.045**2 * ((1 + squared/.045**2).sqrt() - 1), weights).mean()
        projected, _ = project_delta(delta, frames)
        outlines = [outline_at_rows(projected[c.view], es, pts[:, 1], c.side) for c, pts, es, _, _ in cues]
        silhouette = torch.stack([symmetric_contour_mse(outline / s, pts / s)
                                  for outline, (_, pts, _, s, _) in zip(outlines, cues)]).mean()
        face = weighted_mean(squared, weights * face_anchor).sqrt()
        return landmark, silhouette, face

    _, baseline_silhouette, _ = losses(zero)
    info["training_before"] = float(baseline_silhouette.sqrt())

    def accept(candidate, stage, limit, motion):
        candidates = []
        crossings = None
        for alpha in (1, .75, .5, .25):
            d = candidate * alpha
            _, score, face = losses(d)
            displacement = d.detach().numpy()
            if (not score < baseline_silhouette * .90 or (face > face0 + .003).any()
                or float(torch.linalg.vector_norm(d, dim=1).max()) > limit):
                continue
            if stage == "basis" and float(d[window == 0].square().sum(-1).mean().sqrt()) > .0004:
                continue
            if crossings is None:
                crossings = intersecting_pairs(head, model.triangles, motion)
            diagnostics = valid_mesh(head, head + displacement, model.triangles, motion, crossings)
            if diagnostics["new_crossings"] == 0 and diagnostics["flipped_or_degenerate"] == 0:
                candidates.append((float(score), d, diagnostics))
        if not candidates:
            return baseline_silhouette, zero
        score, d, diagnostics = min(candidates, key=lambda item: item[0])
        info[stage + "_geometry_checks"] = diagnostics
        return score, d

    # First attempt: an identity-only change inside the existing 100-component basis.
    beta = torch.nn.Parameter(torch.zeros(model.identity.shape[-1]))
    optimizer = torch.optim.LBFGS([beta], max_iter=40, line_search_fn="strong_wolfe")

    def basis_score():
        optimizer.zero_grad()
        delta = model.identity @ beta
        lm, sil, _ = losses(delta)
        score = lm + 1.3*sil + .35*delta[window < .01].square().sum(-1).mean() / .09**2 + .0019*beta.square().mean()
        score.backward()
        return score

    optimizer.step(basis_score)
    with torch.no_grad():
        basis_delta = model.identity @ beta
        # A basis candidate affects the entire head. Validate all affected triangles.
        basis_motion = np.linalg.norm(basis_delta.numpy(), axis=1) > 1e-8
        _, unconstrained_basis, _ = losses(basis_delta)
        info["training_basis_candidate"] = float(unconstrained_basis.sqrt())
        info["basis_candidate_off_nose_rms"] = float(basis_delta[window == 0].square().sum(-1).mean().sqrt())
        basis_score_value, recorded_basis = accept(basis_delta, "basis", .010, basis_motion)
        info["training_basis"] = float(np.sqrt(float(basis_score_value)))
        # Require negligible off-nose drift and a clear contour gain to use the global basis alone.
        if (float(basis_score_value) < float(baseline_silhouette)*.49
            and float(recorded_basis[window == 0].square().sum(-1).mean().sqrt()) < .0004):
            info["refinement"] = "basis"
            return build_result(model, initial, recorded_basis, frames), info

    # Local displacement is an alternative to moving the entire head using the basis.
    active = np.flatnonzero(window > 0)
    motion = window > 0
    connected = edges[motion[edges].any(axis=1)]
    edge_src = torch.from_numpy(connected.ravel())
    edge_dst = torch.from_numpy(connected[:, ::-1].copy().ravel())
    degree = torch.bincount(edge_src, minlength=len(head)).float().clamp_min(1)
    # Normal-only displacement limits tangential stretching at the nostril rim.
    normals = np.zeros_like(head)
    xyz = head[model.triangles]
    face_normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    for corner in range(3):
        np.add.at(normals, model.triangles[:, corner], face_normals)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-12)
    directions = torch.tensor(normals[active], dtype=torch.float32)
    variable = torch.nn.Parameter(torch.zeros((len(active), 1)))
    local_weight = torch.tensor(window[active], dtype=torch.float32)[:, None]
    limit = .010
    optimizer = torch.optim.Adam([variable], lr=.045)

    def displacement():
        value = local_weight * limit * variable.tanh() * directions
        return zero.index_copy(0, torch.from_numpy(active), value)

    for _ in range(105):
        optimizer.zero_grad()
        delta = displacement()
        lm, sil, _ = losses(delta)
        neighbors = torch.zeros_like(delta).index_add(0, edge_src, delta[edge_dst])
        laplacian = (delta - neighbors / degree[:, None])[active].square().sum(-1).mean() / .09**2
        ridge = delta[active].square().sum(-1).mean() / .09**2
        score = lm + 1.3*sil + 16*laplacian + .28*ridge
        score.backward()
        optimizer.step()

    with torch.no_grad():
        score, delta = accept(displacement(), "local", limit, motion)
        info["training_local"] = float(np.sqrt(float(score)))
        if float(score) < float(baseline_silhouette) * .90:
            info["refinement"] = "local"
        else:
            delta = zero
        info["max_displacement"] = float(torch.linalg.vector_norm(delta, dim=1).max())
        return build_result(model, initial, delta, frames), info


def landmark_pixels(frames, delta, model):
    points = []
    device_weights = model.anchor_weights
    anchor_delta = (delta[model.anchor_vertices] * device_weights[..., None]).sum(1)
    for base, rotate, focal, (w,h), _ in frames:
        anchors = (base[model.anchor_vertices] * device_weights[..., None]).sum(1)
        moved = anchors + (anchor_delta @ rotate) * delta.new_tensor([1,1,-1])
        xy = moved[:, :2] * focal / moved[:, 2:].clamp_min(.08)
        points.append(xy * delta.new_tensor([w,-w]) + delta.new_tensor([w*.5,h*.5]))
    return torch.stack(points)


def build_result(model, initial, delta, frames):
    _, projected = project_delta(delta, frames)
    coords = landmark_pixels(frames, delta, model)
    sizes = torch.tensor([frame[3] for frame in frames])
    surface = torch.tensor(initial["positions"], dtype=torch.float32) + delta
    landmarks = (surface[model.anchor_vertices] * model.anchor_weights[..., None]).sum(1)
    return {**initial, "positions":surface.tolist(), "landmarks":landmarks.tolist(),
            "views":projected.tolist(), "anchorUV":(coords[:,:105] / sizes[:, None]).tolist()}
