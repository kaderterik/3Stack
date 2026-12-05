"""OpenCV CPU matching within the fixed FLAME nasal projections."""

from dataclasses import dataclass

import cv2
import numpy as np

from backend.flame import NOSE
from experiments.nose_45.analysis import anchor, visible_nasal_vertices
from experiments.nose_45.render import project_camera, raster


@dataclass(frozen=True)
class SurfaceMatch:
    vertex: int
    region: str
    normal_offset: float
    confidence: float


def nose_crops(model, views, frames):
    crops = []
    for view, (base, _, focal, size, _) in zip(views, frames):
        coords = project_camera(anchor(base, model), focal, size)
        lm = np.asarray(view.landmarks) * size
        eye_span = np.linalg.norm(lm[33] - lm[263])
        projected = np.vstack((coords[np.isin(model.ids, NOSE)], lm[list(NOSE)]))
        pad = eye_span * np.array([.25, .19])
        bounds = np.r_[np.floor(projected.min(axis=0) - pad), np.ceil(projected.max(axis=0) + pad)].astype(int)
        crops.append(tuple(np.clip(bounds, 0, [*size, *size])))
    return crops


def visible_geometry(model, positions, frames, crops):
    depths = []
    for (base, _, focal, size, _), crop in zip(frames, crops):
        _, surface_depth, _ = raster(base, project_camera(base, focal, size), model.triangles, size, crop, draw=False)
        depths.append(surface_depth)
    return visible_nasal_vertices(model, positions, frames, depths, crops)


def sift_diagnostic(grays, crops, frames):
    """Count reciprocal descriptor matches near the nasal projection. These are diagnostic only."""
    sift = cv2.SIFT_create(nfeatures=160, contrastThreshold=.025)
    features = []
    for gray, (x, y, right, bottom) in zip(grays, crops):
        points, descriptors = sift.detectAndCompute(gray[y:bottom, x:right], None)
        features.append((np.array([p.pt for p in points]).reshape(-1, 2) + [x, y], descriptors))
    results = []
    matcher = cv2.BFMatcher()
    for pair in ((0, 1), (0, 2), (1, 2)):
        (left, a), (right, b) = [features[i] for i in pair]
        if a is None or b is None or min(len(a), len(b)) < 2:
            results.append({"views": pair, "reciprocal_descriptor_pairs": 0, "near_nasal_epipolar": 0})
            continue
        def ratio(p, q):
            return {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(p, q, k=2) if m.distance < .73 * n.distance}
        ab, ba = ratio(a, b), ratio(b, a)
        matches = [(p, q) for p, q in ab.items() if ba.get(q) == p]

        # E estimated from fitted extrinsics. Rigid transform is approximate because per-view expression is frozen.
        def normalized(points, view):
            _, _, focal, (w, h), _ = frames[view]
            return (points - [w/2, h/2]) / (focal*w)
        i, j = pair
        xi = normalized(left, i)
        xj = normalized(right, j)
        base_i, ri, *_ = frames[i]
        base_j, rj, *_ = frames[j]
        reflect = np.diag([1, -1, -1])
        relative = reflect @ ri.T @ rj @ reflect
        translation = (base_j * [1, -1, 1] - (base_i * [1, -1, 1]) @ relative).mean(axis=0)
        tx, ty, tz = translation
        cross = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]])
        essential = cross @ relative.T
        compatible = 0
        for p, q in matches:
            line = essential @ np.r_[xi[p], 1]
            distance = abs(line @ np.r_[xj[q], 1]) / max(np.linalg.norm(line[:2]), 1e-12)
            compatible += int(distance * frames[j][2] * frames[j][3][0] < 3.0)
        results.append({"views": pair, "reciprocal_descriptor_pairs": len(matches), "near_nasal_epipolar": compatible})
    return results


def get_matches(model, views, images, positions, frames):
    crops = nose_crops(model, views, frames)
    candidates, labels, visibility, normals = visible_geometry(model, positions, frames, crops)
    grays = [cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY) for image in images]
    contrasts = [cv2.GaussianBlur(gray.astype(np.float32), (0, 0), .8) for gray in grays]
    hypotheses = np.linspace(-.006, .006, 21)
    axis = np.linspace(-.0034, .0034, 9)
    u, v = np.meshgrid(axis, axis)
    grid = np.stack((u.ravel(), v.ravel()), axis=-1)
    regions = ["bridge", "dorsum", "tip", "alae", "base"]
    counts = {region: {"two_view_visible": 0, "three_view_visible": 0, "testable": 0,
                       "plane_consensus": 0, "accepted": 0} for region in regions}
    matches = []
    coarse_matches = []
    translations = np.array([(x, y) for y in range(-2, 3) for x in range(-2, 3)])
    template = model.template.numpy()
    subnasale_y = anchor(template, model)[model.ids == 2, 1][0]
    for vertex, label, visible in zip(candidates, labels, visibility.T):
        region = "base" if template[vertex, 1] < subnasale_y + .002 and template[vertex, 2] > .053 else str(label)
        counts[region]["two_view_visible"] += int(visible.sum() >= 2)
        counts[region]["three_view_visible"] += int(visible.all())
        if not visible.all():
            continue
        normal = normals[vertex]
        tangent = np.cross([0, 1, 0], normal)
        if np.linalg.norm(tangent) < .13:
            continue
        tangent /= np.linalg.norm(tangent)
        patch_vectors = grid @ np.stack((tangent, np.cross(normal, tangent)))
        offsets = hypotheses[:, None, None] * normal + patch_vectors[None]
        responses, patch_pixels = [], []
        for frame, gray in zip(frames, contrasts):
            base, rotation, focal, size, _ = frame
            eval_camera = base[vertex] + (offsets.reshape(-1, 3) @ rotation) * [1, 1, -1]
            xy = project_camera(eval_camera, focal, size).reshape(len(hypotheses), -1, 2) - .5
            sampled = cv2.remap(gray, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32),
                                cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
            if (sampled < 0).any() or np.std(sampled[len(hypotheses)//2]) < 1.7:
                break
            patch_pixels.append(xy)
            rows = sampled - np.mean(sampled, axis=1, keepdims=True)
            responses.append(rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-8))
        if len(responses) != 3:
            continue
        counts[region]["testable"] += 1
        # Plane hypotheses constrain correspondences to a single 3D point. Require three pairwise
        # high correlations, with two independent depth peaks and the third pair verifying them.
        scores = np.stack([(responses[a] * responses[b]).sum(axis=1) for a, b in ((0, 1), (0, 2), (1, 2))])
        peaks = scores[:2].argmax(axis=1)
        if any(p < 2 or p >= len(hypotheses)-2 for p in peaks) or abs(peaks[0] - peaks[1]) > 2:
            continue
        agreement = min(scores[n, p] - np.max(scores[n, np.abs(np.arange(len(hypotheses)) - p) > 2])
                        for n, p in enumerate(peaks))
        if agreement < .012:
            continue
        best = int(round(peaks.mean()))
        per_pair = scores[:, best]
        if np.min(per_pair) < .57 or np.mean(per_pair) < .72:
            continue
        confidence = float(np.clip((min(per_pair) - .5) * 2 * min(1, agreement / .045), .08, 1))
        match = SurfaceMatch(int(vertex), region, float(hypotheses[best]), confidence)
        coarse_matches.append(match)
        counts[region]["plane_consensus"] += 1
        translated_descriptors = []
        for gray, xy in zip(contrasts, patch_pixels):
            window = xy[best] + translations[:, None, :]
            samples = cv2.remap(gray, window[..., 0].astype(np.float32), window[..., 1].astype(np.float32),
                                cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
            rows = samples - np.mean(samples, axis=1, keepdims=True)
            translated_descriptors.append(rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-8))
        # Check both directions. A high plane correlation can hide a better shifted match in either image.
        pair_shifts = []
        for a, b in ((0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)):
            scores_2d = translated_descriptors[b] @ responses[a][best]
            pair_shifts.append(np.linalg.norm(translations[int(scores_2d.argmax())]))
        if max(pair_shifts) > 1.01:
            continue
        matches.append(match)
        counts[region]["accepted"] += 1
    return matches, counts, sift_diagnostic(grays, crops, frames), coarse_matches
