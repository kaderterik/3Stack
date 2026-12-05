"""Shared-identity FLAME fitting with per-image expression and perspective cameras."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


JAW = [
    (172, 3422), (136, 3421), (150, 3420), (149, 3419), (176, 3444), (148, 3443),
    (152, 3442), (377, 3676), (400, 3677), (378, 3643), (379, 3644), (365, 3646), (397, 3691),
]
NOSE = (168, 6, 197, 195, 5, 4, 129, 98, 97, 2, 326, 327, 358)
LIPS = (0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146,
        178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321,
        324, 375, 402, 405, 409, 415)
INITIAL_FOCAL = 1.3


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


def fit(model: FlameModel, views):
    image = tensor([photo.landmarks for photo in views])
    aspect = tensor([photo.height / photo.width for photo in views])
    xy = torch.stack([image[:, :, 0] - 0.5, (0.5 - image[:, :, 1]) * aspect[:, None]], dim=-1)
    target = xy[:, model.ids, :]
    eye_width = torch.linalg.vector_norm(xy[:, 33] - xy[:, 263], dim=-1).clamp_min(0.075)
    reference_rotations = torch.stack([quaternion_to_rotation(tensor(photo.rotation)) for photo in views])
    yaw = torch.atan2(reference_rotations[:, 0, 2], reference_rotations[:, 2, 2])
    if abs(float(yaw[0])) > 0.40 or yaw[1] * yaw[2] >= 0 or torch.any(torch.abs(yaw[1:]) < 0.30):
        raise ValueError("Önden ve karşılıklı iki çapraz açıdan fotoğraf gerekiyor.")

    weights = torch.ones_like(target[:, :, 0])
    nose = torch.from_numpy(np.isin(model.ids, NOSE))
    lips = torch.from_numpy(np.isin(model.ids, LIPS))
    weights[:, nose] = 2.6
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
    weights /= weights.sum(dim=1, keepdim=True)

    rotated = torch.einsum("vij,lj->vli", reference_rotations, model.anchor_template[:105])[:, :, :2]
    observed = target[:, :105]
    p_center = rotated.mean(dim=1)
    u_center = observed.mean(dim=1)
    a, b = rotated - p_center[:, None, :], observed - u_center[:, None, :]
    scale = (a*b).sum(dim=(1, 2)) / a.square().sum(dim=(1, 2)).clamp_min(1e-7)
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
            "normalizedRms": float((squared * weights).sum(dim=1).mean().sqrt()),
            "noseRms": float(squared[:, nose].mean().sqrt()),
            "perView": (squared * weights).sum(dim=1).sqrt().tolist(),
        }

    def loss():
        residual, _ = evaluate()
        # Pseudo-Huber downweights unstable edge landmarks and missed eye contours.
        robust = 0.065**2 * ((1 + residual.square().sum(dim=-1) / 0.065**2).sqrt() - 1)
        reprojection = (robust * weights).sum(dim=1).mean()
        shape_prior = 0.0019 * beta.square().mean()
        expression_prior = 0.0045 * expression.square().mean()
        camera_prior = 0.0013 * angles.square().mean() + 0.0025 * log_focal.square().mean()
        camera_prior += 0.0009 * log_distance.square().mean() + 0.001 * translation.square().mean()
        return reprojection + shape_prior + expression_prior + camera_prior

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

    optimizer = torch.optim.LBFGS(params, max_iter=35, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        score = loss()
        score.backward()
        return score

    optimizer.step(closure)
    with torch.no_grad():
        metrics = statistics()
        _, cameras = evaluate()
        # Keeping the exported expression neutral lets simulation start with the shared anatomy.
        head = model.template + torch.einsum("nck,k->nc", model.identity, beta)
        per_image = head[None, :, :] + torch.einsum("nck,vk->vnc", model.expression, expression)
        coordinates, depth = project(per_image, *cameras)
        sample_uv = torch.stack([coordinates[:, :, 0] + 0.5, 0.5 - coordinates[:, :, 1] / aspect[:, None], depth], dim=-1)
        per_view_anchors = torch.einsum("lv,ilvc->ilc", model.anchor_weights, per_image[:, model.anchor_vertices])
        anchor_uv, _ = project(per_view_anchors, *cameras)
        anchor_uv = torch.stack([anchor_uv[:, :, 0] + 0.5, 0.5 - anchor_uv[:, :, 1] / aspect[:, None]], dim=-1)
        landmarks = torch.einsum("lv,lvc->lc", model.anchor_weights, head[model.anchor_vertices])
        if not torch.isfinite(head).all() or not torch.isfinite(sample_uv).all() or metrics["normalizedRms"] > 0.23:
            raise ValueError("Fotoğraflar ortak FLAME geometrisine güvenilir biçimde hizalanamadı.")
        return {
            "positions": head.tolist(), "triangles": model.triangles.reshape(-1).tolist(),
            "landmarks": landmarks.tolist(), "sourceIndices": model.ids.tolist(),
            "views": sample_uv.tolist(),
            "anchorUV": anchor_uv[:, :105].tolist(),
            "metrics": {"initial": initial, "cameraOnly": camera_only, "optimized": metrics,
                        "shapeL2": float(beta.norm()), "expressionL2": expression.norm(dim=1).tolist(),
                        "focal": cameras[3].tolist(), "distance": cameras[2].tolist()},
        }
