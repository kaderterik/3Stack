"""Estimate perspective cameras with a disjoint set of non-nasal observations."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from backend.flame import NOSE, quaternion_to_rotation, tensor
from experiments.nose_45.analysis import anchor
from experiments.nose_45.render import project_camera
from experiments.nose_silhouette.observations import eye_span
from experiments.nose_silhouette.refine import recover_frame

# Eye canthi and surrounding brow geometry are stronger pose references than lips or jaw contours.
CANTHI = (33, 133, 263, 362)
BROWS = (46, 52, 53, 63, 65, 66, 70, 105, 107, 276, 282, 283, 293, 295, 296, 300, 334, 336)
LIDS = (7, 144, 145, 153, 154, 157, 158, 159, 160, 161, 163, 249, 373, 374, 380, 381, 385, 386, 387, 388, 390)
MOUTH_CORNERS = (61, 291)
CHIN = (152,)


def pose_pixels(vertices, rotation, shift, log_camera, size):
    distance, focal = np.exp(log_camera)
    cam = vertices @ rotation
    cam[:, :2] += shift
    cam[:, 2] = distance - cam[:, 2]
    return project_camera(cam, focal, size), cam


def estimate_cameras(model, views, start, shape="fitted", group="all", focal_scale=1.0):
    """B's expression/shape seed is used as a fixed prior. No nose landmark is read by the objective."""
    neutral = np.asarray(start["positions"])
    prior = recover_frame(model, start, views)
    rows, frames = [], []
    for i, (view, (camera, rotation, focal, size, _)) in enumerate(zip(views, prior)):
        distance = start["metrics"]["distance"][i]
        camera_z_up = np.column_stack((camera[:, :2], distance - camera[:, 2]))
        # Translation comes from the known backend convention. Use the same rigid reconstruction
        # for all candidate cameras, including the alternate neutral template.
        shift0 = (camera_z_up - neutral @ rotation).mean(axis=0)[:2]
        posed_world = (camera_z_up - [*shift0, 0]) @ rotation.T
        if shape == "template":
            posed_world += model.template.numpy() - neutral
        anchors = anchor(posed_world, model)
        pixels = np.asarray(view.landmarks) * size
        target = pixels[model.ids]
        scale = eye_span(pixels)
        raw_yaw = float(np.arctan2(rotation[2, 0], rotation[2, 2]))
        weights = np.zeros(len(model.ids))
        for ids, weight in ((CANTHI, 1.0), (BROWS, .60), (LIDS, .30), (MOUTH_CORNERS, .26), (CHIN, .39)):
            weights[np.isin(model.ids, ids)] = weight
        if group == "upper":
            weights[np.isin(model.ids, MOUTH_CORNERS + CHIN)] = 0
        assert not weights[np.isin(model.ids, NOSE)].any()
        far_side = np.maximum(np.sign(raw_yaw) * anchors[:, 0], 0) / .055
        weights *= 1 - .65 * np.clip(far_side, 0, 1) * min(abs(raw_yaw) / .80, 1)
        weights *= ((target > 3) & (target < np.asarray(size) - 3)).all(axis=1)
        keep = weights > 0
        if keep.sum() < 20:
            raise ValueError(f"Insufficient non-nasal camera observations in view {i}.")
        x0 = np.r_[np.zeros(3), shift0, np.log([distance * focal_scale, focal * focal_scale])]

        def transform(params):
            r = rotation @ Rotation.from_rotvec(params[:3]).as_matrix().T
            return r, params[3:5], params[5:7]

        def residual(params):
            reproj, _ = pose_pixels(anchors[keep], *transform(params), size)
            error = (reproj - target[keep]) * np.sqrt(weights[keep, None]) / scale
            weak_pose_prior = .024 * params[:3]
            focal_prior = .15 * (params[6] - x0[6])
            return np.r_[error.ravel(), weak_pose_prior, focal_prior]

        half_range = np.array([.36, .36, .34, .14, .14, .40, .35])
        solution = least_squares(residual, x0, bounds=(x0 - half_range, x0 + half_range),
                                 loss="soft_l1", f_scale=.017, max_nfev=75)
        final_rotation, shift, log_camera = transform(solution.x)
        final_dist, final_focal = np.exp(log_camera)
        _, base = pose_pixels(posed_world, final_rotation, shift, log_camera, size)
        reprojection = pose_pixels(anchors[keep], final_rotation, shift, log_camera, size)[0]
        yaw, pitch, roll = Rotation.from_matrix(final_rotation.T).as_euler("YXZ")
        nominal_yaw = 0 if i == 0 else np.sign(yaw) * np.pi / 4
        nominal_rotation = Rotation.from_euler("YXZ", [nominal_yaw, pitch, roll]).as_matrix().T

        def nominal_error(params):
            xy, _ = pose_pixels(anchors[keep], nominal_rotation, params[:2], params[2:], size)
            return ((xy - target[keep]) * np.sqrt(weights[keep, None]) / scale).ravel()

        nominal_x0 = np.r_[shift, log_camera]
        nominal_bounds = np.array([.14, .14, .40, .35])
        nominal_fit = least_squares(nominal_error, nominal_x0, bounds=(nominal_x0 - nominal_bounds, nominal_x0 + nominal_bounds),
                                     loss="soft_l1", f_scale=.017, max_nfev=60)
        nominal_pixels, _ = pose_pixels(anchors[keep], nominal_rotation, nominal_fit.x[:2], nominal_fit.x[2:], size)
        mp = quaternion_to_rotation(tensor(view.rotation)).numpy()
        rows.append({
            "yaw_deg": float(np.degrees(np.arctan2(final_rotation[2, 0], final_rotation[2, 2]))),
            "seed_yaw_deg": float(np.degrees(raw_yaw)),
            "mediapipe_yaw_deg": float(np.degrees(np.arctan2(mp[0, 2], mp[2, 2]))),
            "focal_px": float(final_focal * size[0]), "distance_model_units": float(final_dist),
            "non_nasal_anchor_count": int(keep.sum()),
            "non_nasal_rms_px": float(np.sqrt(np.square(reprojection - target[keep]).sum(axis=1).mean())),
            "nominal_yaw_deg": float(np.degrees(nominal_yaw)),
            "forced_nominal_yaw_rms_px": float(np.sqrt(np.square(nominal_pixels - target[keep]).sum(axis=1).mean())),
            "converged": bool(solution.success),
        })
        frames.append((base, final_rotation, final_focal, size, 0.0))
    return frames, rows
