"""Shared-identity FLAME fitting with per-image expression and perspective cameras."""

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn


JAW = [
    (172, 3422), (136, 3421), (150, 3420), (149, 3419), (176, 3444), (148, 3443),
    (152, 3442), (377, 3676), (400, 3677), (378, 3643), (379, 3644), (365, 3646), (397, 3691),
]
NOSE_REGIONS = {
    "bridge": (168, 6),
    "dorsum": (197, 195, 5),
    "tip": (4, 2),  # Tip and the subnasale at the columella base.
    "alae": (129, 98, 97, 326, 327, 358),
}
NOSE = tuple(index for region in NOSE_REGIONS.values() for index in region)
LIPS = (0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146,
        178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321,
        324, 375, 402, 405, 409, 415)
INITIAL_FOCAL = 1.3
VIEW_NAMES = ("Ön", "Sağ çapraz", "Sol çapraz")
MIN_NOSE_POINTS = 7
BASE_NOSE_WEIGHT = 2.6
REFINE_NOSE_WEIGHT = 10.0


@dataclass(frozen=True)
class QualityLimits:
    overall: float = 0.085
    nose: float = 0.060
    view: float = 0.115
    view_nose: float = 0.085

    def __post_init__(self):
        if not all(0 < value < 1 for value in asdict(self).values()):
            raise ValueError("FLAME quality limits must be finite fractions between 0 and 1.")


class FitQualityError(ValueError):
    def __init__(self, code, message, quality=None):
        super().__init__(message)
        self.code = code
        self.quality = quality


def tensor(array):
    return torch.as_tensor(array, dtype=torch.float32)


@dataclass(frozen=True)
class FlameModel:
    template: torch.Tensor
    identity: torch.Tensor
    expression: torch.Tensor
    triangles: np.ndarray
    anchor_vertices: torch.Tensor
    anchor_weights: torch.Tensor
    ids: np.ndarray
    anchor_template: torch.Tensor
    anchor_identity: torch.Tensor
    anchor_expression: torch.Tensor

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as model:
            template, identity, expression = (tensor(model[k]) for k in ("template", "identity", "expression"))
            triangles = model["triangles"]
            vertices = model["anchor_vertices"]
            weights = model["anchor_weights"]
            ids = model["source_indices"]
        if (template.shape != (5023, 3) or identity.shape != (5023, 3, 100)
            or expression.shape != (5023, 3, 40) or triangles.shape != (9976, 3)
            or vertices.shape != (105, 3) or weights.shape != (105, 3) or ids.shape != (105,)):
            raise ValueError("FLAME model bundle is incompatible.")
        jaw_ids, jaw_vertices = np.asarray(JAW).T
        if len(np.unique(ids)) != 105 or not np.isin(NOSE, ids).all():
            raise ValueError("FLAME MediaPipe nose correspondences are incomplete.")
        ids = np.concatenate([ids, jaw_ids])
        vertices = torch.as_tensor(np.vstack([vertices, np.repeat(jaw_vertices[:, None], 3, axis=1)]), dtype=torch.long)
        weights = tensor(np.vstack([weights, np.tile([1, 0, 0], (len(JAW), 1))]))
        return cls(
            template, identity, expression, triangles, vertices, weights, ids,
            torch.einsum("lv,lvc->lc", weights, template[vertices]),
            torch.einsum("lv,lvck->lck", weights, identity[vertices]),
            torch.einsum("lv,lvck->lck", weights, expression[vertices]),
        )


def quaternion_to_rotation(quaternion):
    x, y, z, w = quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)
    return torch.stack([
        1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w),
        2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w),
        2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y),
    ]).reshape(3, 3)


def exp_rotation(angles):
    x, y, z = angles.unbind(-1)
    zero = torch.zeros_like(x)
    matrix = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1)
    return torch.matrix_exp(matrix.reshape(-1, 3, 3))


def project(points, rotation, shift, distance, focal):
    # Head frame: +X right, +Y up, +Z towards the camera at zero rotation.
    # Image frame at 3D fit: centered, +Y up, normalized by image width on both axes.
    rotated = torch.bmm(points, rotation.transpose(1, 2))
    depth = (distance[:, None] - rotated[:, :, 2]).clamp_min(0.08)
    xy = (rotated[:, :, :2] + shift[:, None, :]) * focal[:, None, None] / depth[:, :, None]
    return xy, depth


def nose_visibility(projected, depth, triangles, anchors, anchor_depth):
    """Ray test in image space using perspective-correct depth on the fitted mesh."""
    a, b, c = np.moveaxis(projected[triangles], 1, 0)
    ab, ac = b - a, c - a
    determinant = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    valid = np.abs(determinant) > 1e-10
    safe = np.where(valid, determinant, 1)
    offset = anchors[:, None, :] - a
    wb = (offset[..., 0] * ac[:, 1] - offset[..., 1] * ac[:, 0]) / safe
    wc = (ab[:, 0] * offset[..., 1] - ab[:, 1] * offset[..., 0]) / safe
    wa = 1 - wb - wc
    inside = valid & (np.minimum(np.minimum(wa, wb), wc) >= -1e-5)
    da, db, dc = (1 / depth[triangles]).T
    nearest = np.where(inside, wa * da + wb * db + wc * dc, 0).max(axis=1)
    # Tolerance allows a small discrepancy between coarse shape and the actual nasal surface.
    return (nearest == 0) | (nearest <= 1 / np.maximum(anchor_depth - 0.0025, 0.001))


def weighted_mean(values, weights):
    return (values * weights).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1e-8)


def check_quality(quality, limits):
    problems = []
    for key, maximum, label in (("perView", limits.view, "genel hizalama"),
                                ("nosePerView", limits.view_nose, "burun hizalaması")):
        for name, value in zip(VIEW_NAMES, quality[key]):
            if not value <= maximum:
                problems.append(f"{name} ({label} %{100 * value:.1f}, sınır %{100 * maximum:.1f})")
    if not quality["rms"] <= limits.overall:
        problems.append("genel yüz hizalaması")
    if not quality["noseRms"] <= limits.nose:
        problems.append("genel burun hizalaması")
    if problems:
        raise FitQualityError(
            "fit_quality",
            f"Fotoğraf hizalaması yetersiz. {', '.join(problems)}. "
            "Burnun tamamen kadrajda olduğu önden ve karşılıklı iki çapraz fotoğrafı yeniden yükleyin.",
            quality,
        )


def fit(model: FlameModel, views, *, limits=QualityLimits(), nose_weight=REFINE_NOSE_WEIGHT, allow_nose_review=False):
    image = tensor([photo.landmarks for photo in views])
    aspect = tensor([photo.height / photo.width for photo in views])
    xy = torch.stack([image[:, :, 0] - 0.5, (0.5 - image[:, :, 1]) * aspect[:, None]], dim=-1)
    target = xy[:, model.ids, :]
    eye_width = torch.linalg.vector_norm(xy[:, 33] - xy[:, 263], dim=-1).clamp_min(0.075)
    reference_rotations = torch.stack([quaternion_to_rotation(tensor(photo.rotation)) for photo in views])
    yaw = torch.atan2(reference_rotations[:, 0, 2], reference_rotations[:, 2, 2])
    if (abs(float(yaw[0])) > 0.40 or yaw[1] * yaw[2] >= 0
        or torch.any((yaw[1:3].abs() < 0.30) | (yaw[1:3].abs() > 1.23))):
        raise FitQualityError("photo_angles", "Önden ve karşılıklı iki çapraz açıdan fotoğraf gerekiyor.")
    profile_yaw = yaw[3:]
    if (torch.any((profile_yaw.abs() < 1.13) | (profile_yaw.abs() > 1.93))
        or (len(profile_yaw) == 2 and profile_yaw[0] * profile_yaw[1] >= 0)):
        raise FitQualityError("profile_angles", "İsteğe bağlı profiller yaklaşık 90° ve karşılıklı açılardan olmalı.")
    if len(views) > 3:
        # The distance between the eyes is foreshortened at 90°.
        height = torch.linalg.vector_norm(xy[:, 10] - xy[:, 152], dim=-1)
        eye_width[3:] = (height[3:] * eye_width[0] / height[0].clamp_min(.10)).clamp_min(.075)

    weights = torch.ones_like(target[:, :, 0])
    nose = torch.from_numpy(np.isin(model.ids, NOSE))
    lips = torch.from_numpy(np.isin(model.ids, LIPS))
    weights[:, nose] = BASE_NOSE_WEIGHT
    weights[:, lips] = 0.80
    weights[0, 105:] = 1.30
    weights[1:, 105:] = 0.0
    weights[1:, model.ids == 152] = 0.45
    # A face turned right or left partially occludes the far eye and far lip.
    # Geometry-side attenuation is mild for the nose and symmetric across cameras.
    side = model.anchor_template[:, 0][None, :] * yaw[:, None]
    outer = side / 0.045
    occluded = (1 - 0.52 * outer.clamp(0, 1) * (yaw.abs()[:, None] / 0.96).clamp(0, 1))
    weights *= occluded
    legacy_weights = weights / weights.sum(dim=1, keepdim=True)
    in_frame = ((image[:, model.ids, :] > 0.005) & (image[:, model.ids, :] < 0.995)).all(dim=-1)
    training_weights = weights * in_frame
    nose_ids = model.ids[nose.numpy()]
    in_frame_nose = in_frame[:, nose]
    in_frame_nose[3:] &= side[3:, nose] < .006
    visible_nose = in_frame_nose
    region_masks = {name: torch.from_numpy(np.isin(nose_ids, ids)) for name, ids in NOSE_REGIONS.items()}

    rotated = torch.einsum("vij,lj->vli", reference_rotations, model.anchor_template[:105])[:, :, :2]
    observed = target[:, :105]
    camera_mask = in_frame[:, :105]
    if len(views) > 3:
        # Far-side landmarks in full profile can be inferred by the detector.
        camera_mask = camera_mask.clone()
        camera_mask[3:] &= side[3:, :105] < .006
        training_weights[3:] *= side[3:] < .006
    if (camera_mask[:3].sum(dim=1) < 70).any() or (camera_mask[3:].sum(dim=1) < 22).any():
        raise FitQualityError("face_coverage", "Yüz noktalarının bir bölümü kadraj dışında. Yüzün tamamını kadraja alın.")
    p_center = weighted_mean(rotated.transpose(1, 2), camera_mask[:, None, :])
    u_center = weighted_mean(observed.transpose(1, 2), camera_mask[:, None, :])
    a, b = rotated - p_center[:, None, :], observed - u_center[:, None, :]
    scale = ((a*b).sum(dim=-1) * camera_mask).sum(dim=1) / (a.square().sum(dim=-1) * camera_mask).sum(dim=1).clamp_min(1e-7)
    if torch.any(scale <= 0):
        raise ValueError("Kamera ile MediaPipe koordinatları hizalanamadı.")
    init_distance = (INITIAL_FOCAL / scale).clamp(0.27, 3.7)
    init_shift = u_center / scale[:, None] - p_center

    beta = nn.Parameter(torch.zeros(model.identity.shape[-1]))
    expression = nn.Parameter(torch.zeros(len(views), model.expression.shape[-1]))
    angles = nn.Parameter(torch.zeros(len(views), 3))
    translation = nn.Parameter(torch.zeros(len(views), 2))
    log_distance = nn.Parameter(torch.zeros(len(views)))
    log_focal = nn.Parameter(torch.zeros(len(views)))

    def evaluate():
        # Bound the camera correction without putting optimizer parameters on a hard boundary.
        rotation = torch.bmm(exp_rotation(0.55 * angles.tanh()), reference_rotations)
        distance = init_distance * (0.75 * log_distance.tanh()).exp()
        focal = INITIAL_FOCAL * (0.65 * log_focal.tanh()).exp()
        shift = init_shift + 0.14 * translation.tanh()
        shared = model.anchor_template + torch.einsum("lck,k->lc", model.anchor_identity, beta)
        anchors = shared[None, :, :] + torch.einsum("lck,vk->vlc", model.anchor_expression, expression)
        predicted, _ = project(anchors, rotation, shift, distance, focal)
        residual = (predicted - target) / eye_width[:, None, None]
        return residual, (rotation, shift, distance, focal)

    def statistics():
        residual, _ = evaluate()
        squared = residual.square().sum(dim=-1)
        return {
            "normalizedRms": float((squared * legacy_weights).sum(dim=1).mean().sqrt()),
            "noseRms": float(squared[:, nose].mean().sqrt()),
            "perView": (squared * legacy_weights).sum(dim=1).sqrt().tolist(),
        }

    def visible_anchors(cameras, surface, subset):
        landmarks = torch.einsum("lv,ilvc->ilc", model.anchor_weights[subset], surface[:, model.anchor_vertices[subset]])
        mesh_xy, mesh_z = project(surface, *cameras)
        anchor_xy, anchor_z = project(landmarks, *cameras)
        return torch.from_numpy(np.stack([
            nose_visibility(p.numpy(), z.numpy(), model.triangles, a.numpy(), d.numpy())
            for p, z, a, d in zip(mesh_xy, mesh_z, anchor_xy, anchor_z)
        ]))

    def trusted_nose(cameras, surface):
        return in_frame_nose & visible_anchors(cameras, surface, nose)

    def photo_surfaces():
        shared = model.template + torch.einsum("nck,k->nc", model.identity, beta)
        return shared[None] + torch.einsum("nck,vk->vnc", model.expression, expression)

    def require_nose_coverage():
        enough = visible_nose.sum(dim=1) >= MIN_NOSE_POINTS
        center = region_masks["bridge"] | region_masks["dorsum"] | torch.from_numpy(nose_ids == 4)
        enough &= visible_nose[:, center].sum(dim=1) >= 4
        if not enough[:3].all():
            bad = ", ".join(name for name, ok in zip(VIEW_NAMES, enough[:3]) if not ok)
            raise FitQualityError(
                "nose_coverage",
                f"Burun noktaları yeterince görünmüyor ({bad}). Burnun tamamı kadrajda ve açıkta olmalı.",
            )
        if any(not (visible_nose[:3] & region).any() for region in region_masks.values()):
            raise FitQualityError("nose_coverage", "Burun bölgeleri yeterince görünmüyor. Burnun tamamını açıkta bırakın.")

    def loss():
        residual, _ = evaluate()
        # Pseudo-Huber downweights unstable edge landmarks and missed eye contours.
        robust = 0.065**2 * ((1 + residual.square().sum(dim=-1) / 0.065**2).sqrt() - 1)
        reprojection = view_mean(weighted_mean(robust, training_weights))
        shape_prior = 0.0019 * beta.square().mean()
        expression_prior = 0.0045 * expression.square().mean()
        camera_prior = 0.0013 * angles.square().mean() + 0.0025 * log_focal.square().mean()
        camera_prior += 0.0009 * log_distance.square().mean() + 0.001 * translation.square().mean()
        return reprojection + shape_prior + expression_prior + camera_prior

    def view_mean(values):
        # Keep the three validated core views dominant when profiles are supplied.
        return (values[:3].sum() + .35 * values[3:].sum()) / (3 + .35 * len(values[3:]))

    camera_parameters = [angles, translation, log_distance, log_focal]
    params = [beta, expression, *camera_parameters]
    with torch.no_grad():
        initial = statistics()

    # Fit pose initially on a mean head, then jointly optimize the shared shape and expressions.
    for optimized, steps in ((camera_parameters, 55), (params, 155)):
        optimizer = torch.optim.Adam(optimized, lr=0.027)
        for _ in range(steps):
            for parameter in params:
                parameter.grad = None
            loss().backward()
            optimizer.step()
        if optimized is camera_parameters:
            with torch.no_grad():
                camera_only = statistics()
                _, cameras = evaluate()
                surface = photo_surfaces()
                visible_nose = trusted_nose(cameras, surface)
                if len(views) > 3:
                    profile_cameras = tuple(parameter[3:] for parameter in cameras)
                    training_weights[3:] *= visible_anchors(profile_cameras, surface[3:], slice(None))
                require_nose_coverage()
                face_weights = training_weights[:, ~nose]
                # Give each view equal total nasal weight, regardless of the number of visible points.
                nasal_weights = visible_nose / visible_nose.sum(dim=1, keepdim=True).clamp_min(1)
                training_weights[:, nose] = nasal_weights * BASE_NOSE_WEIGHT * int(nose.sum())
                training_weights[:, nose] *= face_weights.sum(dim=1, keepdim=True) / face_weights.sum(dim=1).mean()

    optimizer = torch.optim.LBFGS(params, max_iter=35, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        score = loss()
        score.backward()
        return score

    optimizer.step(closure)
    with torch.no_grad():
        coarse_beta = beta.detach().clone()
        coarse_residual, cameras = evaluate()
        visible_nose = trusted_nose(cameras, photo_surfaces())
        require_nose_coverage()
        coarse_face = weighted_mean(coarse_residual[:, ~nose].square().sum(dim=-1), face_weights).sqrt()
        coarse_nose = view_mean(weighted_mean(coarse_residual[:, nose].square().sum(dim=-1), visible_nose))

    # Refine identity only. Holding cameras and expressions fixed prevents either from absorbing nasal errors.
    refine = torch.optim.LBFGS([beta], max_iter=45, line_search_fn="strong_wolfe")

    def refine_closure():
        refine.zero_grad()
        residual, _ = evaluate()
        robust = 0.035**2 * ((1 + residual.square().sum(dim=-1) / 0.035**2).sqrt() - 1)
        face_loss = view_mean(weighted_mean(robust[:, ~nose], face_weights))
        nasal_loss = view_mean(weighted_mean(robust[:, nose], visible_nose))
        delta = torch.einsum("lck,k->lc", model.anchor_identity[~nose], beta - coarse_beta)
        other_features = delta.square().sum(dim=-1).mean() / 0.09**2
        score = face_loss + nose_weight * (len(NOSE) / 105) * nasal_loss + 0.20 * other_features + 0.0019 * beta.square().mean()
        score.backward(inputs=[beta])
        return score

    refine.step(refine_closure)
    with torch.no_grad():
        refined_beta = beta.detach().clone()
        chosen_beta = coarse_beta
        best_nose = coarse_nose
        for amount in (1.0, 0.5, 0.25, 0.125):
            beta.copy_(coarse_beta.lerp(refined_beta, amount))
            residual, _ = evaluate()
            squared = residual.square().sum(dim=-1)
            face = weighted_mean(squared[:, ~nose], face_weights).sqrt()
            nasal = view_mean(weighted_mean(squared[:, nose], visible_nose))
            if (face[:3] <= coarse_face[:3] + 0.0015).all() and face[:3].mean() <= coarse_face[:3].mean() + 0.00075 and nasal < best_nose:
                best_nose = nasal
                chosen_beta = beta.detach().clone()
        beta.copy_(chosen_beta)
        metrics = statistics()
        residual, cameras = evaluate()
        squared = residual.square().sum(dim=-1)
        face_mse = weighted_mean(squared[:, ~nose], face_weights)
        # Score the nose that will actually ship in the neutral GLB. The per-photo
        # expression used for fitting/texture can otherwise hide a neutral mismatch.
        head = model.template + torch.einsum("nck,k->nc", model.identity, beta)
        landmarks = torch.einsum("lv,lvc->lc", model.anchor_weights, head[model.anchor_vertices])
        neutral_surface = head[None].expand(len(views), -1, -1)
        visible_nose = trusted_nose(cameras, neutral_surface)
        require_nose_coverage()
        neutral_nose, _ = project(landmarks[None, nose].expand(len(views), -1, -1), *cameras)
        nasal_squared = ((neutral_nose - target[:, nose]) / eye_width[:, None, None]).square().sum(dim=-1)
        nose_mse = weighted_mean(nasal_squared, visible_nose)
        # Keep the general fit metric comparable with prior runs. Nose acceptance is separate.
        fit_mse = weighted_mean(squared, training_weights)
        region_rms = {}
        for name, region in region_masks.items():
            mask = visible_nose & region
            region_rms[name] = float(weighted_mean(nasal_squared, mask)[mask.any(dim=1)].mean().sqrt())
        quality = {
            "rms": float(fit_mse[:3].mean().sqrt()), "perView": fit_mse[:3].sqrt().tolist(),
            "faceRms": float(face_mse[:3].mean().sqrt()), "facePerView": face_mse[:3].sqrt().tolist(),
            "noseRms": float(nose_mse[:3].mean().sqrt()), "nosePerView": nose_mse[:3].sqrt().tolist(),
            "noseRegions": region_rms,
            "noseSourceIndices": nose_ids.tolist(), "noseVisibility": visible_nose.tolist(),
            "limits": asdict(limits), "noseWeight": nose_weight,
        }
        # Keeping the exported expression neutral lets simulation start with the shared anatomy.
        per_image = head[None, :, :] + torch.einsum("nck,vk->vnc", model.expression, expression)
        coordinates, depth = project(per_image, *cameras)
        sample_uv = torch.stack([coordinates[:, :, 0] + 0.5, 0.5 - coordinates[:, :, 1] / aspect[:, None], depth], dim=-1)
        per_view_anchors = torch.einsum("lv,ilvc->ilc", model.anchor_weights, per_image[:, model.anchor_vertices])
        anchor_uv, _ = project(per_view_anchors, *cameras)
        anchor_uv = torch.stack([anchor_uv[:, :, 0] + 0.5, 0.5 - anchor_uv[:, :, 1] / aspect[:, None]], dim=-1)
        if not torch.isfinite(head).all() or not torch.isfinite(sample_uv).all():
            raise FitQualityError("fit_quality", "Fotoğraflar ortak FLAME geometrisine güvenilir biçimde hizalanamadı.")
        review = False
        try:
            check_quality(quality, limits)
        except FitQualityError:
            face_accepted = quality["faceRms"] <= limits.overall and all(v <= limits.view for v in quality["facePerView"])
            nose_rejected = quality["noseRms"] > limits.nose or any(v > limits.view_nose for v in quality["nosePerView"])
            if not (allow_nose_review and face_accepted and nose_rejected):
                raise
            review = True
        return {
            "positions": head.tolist(), "triangles": model.triangles.reshape(-1).tolist(),
            "landmarks": landmarks.tolist(), "sourceIndices": model.ids.tolist(),
            "views": sample_uv.tolist(),
            "anchorUV": anchor_uv[:, :105].tolist(),
            "editing": {"rotations": cameras[0].tolist(), "anchorVertices": model.anchor_vertices.tolist(),
                        "anchorWeights": model.anchor_weights.tolist(), "requiresReview": review,
                        "cameraOffsets": torch.cat([cameras[1], cameras[2][:, None]], dim=1).tolist()},
            "metrics": {"initial": initial, "cameraOnly": camera_only, "optimized": metrics, "quality": quality,
                        "shapeL2": float(beta.norm()), "expressionL2": expression.norm(dim=1).tolist(),
                        "focal": cameras[3].tolist(), "distance": cameras[2].tolist()},
        }
