"""Check Pixel3DMM compatibility without importing its CUDA-only tracker or reading photos."""

import argparse
import json
from pathlib import Path
import platform
from shutil import which
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def obj_geometry(path):
    rows = {key: [] for key in ("v", "vt", "f")}
    for line in path.read_text().splitlines():
        key, *values = line.split() or [""]
        if key in rows:
            rows[key].append(values)
    faces = np.array([[int(term.split("/")[0]) - 1 for term in face] for face in rows["f"]])
    face_uv = np.array([[int(term.split("/")[1]) - 1 for term in face] for face in rows["f"]])
    return np.array(rows["v"], dtype=float), faces, np.array(rows["vt"], dtype=float), face_uv


def similarity_rms(asset, template):
    a, b = asset - asset.mean(axis=0), template - template.mean(axis=0)
    u, values, v = np.linalg.svd(a.T @ b)
    correction = np.diag([1, 1, np.linalg.det(u @ v)])
    scale = (values * correction.diagonal()).sum() / np.square(a).sum()
    residual = scale * a @ (u @ correction @ v) - b
    return float(np.sqrt(np.square(residual).sum(axis=1).mean()))


def compare_no_jaw(path, template, triangles, identity, expression):
    # Parse a trusted, officially acquired FLAME pickle with the repository's restricted loader.
    sys.path.insert(0, str(ROOT / "frontend/tools"))
    from prepare_flame import read_pickle, unpack_array

    model = read_pickle(path)
    basis = unpack_array(model["shapedirs"])
    vertices = unpack_array(model["v_template"])
    faces = unpack_array(model["f"])
    aligned_order = np.array_equal(faces, triangles) and vertices.shape == template.shape
    result = {"status": "compared", "faces_exact": bool(aligned_order), "basis_shape": list(basis.shape)}
    if aligned_order:
        result.update(
            neutral_rms=float(np.linalg.norm(vertices - template) / np.sqrt(len(vertices))),
            first_identity_max_abs=float(np.max(np.abs(basis[:, :, :identity.shape[-1]] - identity))),
            first_expression_max_abs=float(np.max(np.abs(basis[:, :, 300:300+expression.shape[-1]] - expression))),
        )
    return result


def capabilities():
    import torch

    try:
        torch.empty(1, device="cuda")
        cuda_probe = "ok"
    except (RuntimeError, AssertionError) as error:
        cuda_probe = str(error)
    mps = torch.backends.mps
    return {
        "os": platform.platform(), "architecture": platform.machine(), "python": platform.python_version(),
        "torch": torch.__version__, "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(), "cuda_allocation": cuda_probe,
        "mps_built": mps.is_built(), "mps_available": mps.is_available(),
        "nvcc": bool(which("nvcc")), "nvidia_smi": bool(which("nvidia-smi")),
    }


def main(args):
    with np.load(args.model, allow_pickle=False) as model:
        template, triangles, identity, expression = (model[key] for key in ("template", "triangles", "identity", "expression"))
    asset_root = args.upstream / "assets"
    vertices, faces, corner_uv, face_uv = obj_geometry(asset_root / "head_template.obj")
    vertex_uv = np.load(asset_root / "flame_uv_coords.npy", allow_pickle=False)
    valid = np.load(asset_root / "uv_valid_verty_noEyes_noEyeRegion_debug_wEars.npy", allow_pickle=False)
    corner_error = np.abs(corner_uv[face_uv] - vertex_uv[faces]).max(axis=-1)
    same_topology = np.array_equal(faces, triangles)
    nose_patch = np.flatnonzero(
        (np.abs(template[:, 0]) < .024) & (template[:, 1] > -.033)
        & (template[:, 1] < .027) & (template[:, 2] > .045)
    )
    comparison = {
        "open_bundle_vertices": len(template), "upstream_obj_vertices": len(vertices),
        "triangles": len(triangles), "upstream_obj_triangles": len(faces),
        "obj_faces_exact_including_order_and_winding": bool(same_topology),
        "same_index_obj_geometry_rms_after_similarity": similarity_rms(vertices, template) if same_topology else None,
        "canonical_uv_vertex_entries": list(vertex_uv.shape), "obj_corner_uv_entries": len(corner_uv),
        "obj_corner_uv_fraction_matching_per_vertex_to_1e_5": float((corner_error < 1e-5).mean()),
        "valid_uv_vertices": len(valid), "valid_uv_indices_in_range": bool((valid >= 0).all() and (valid < len(template)).all()),
        "open_nose_patch_vertices": len(nose_patch),
        "open_nose_patch_vertices_in_valid_uv_table": int(np.intersect1d(nose_patch, valid).size) if same_topology else None,
        "open_bundle_shape_components": identity.shape[-1], "open_bundle_expression_components": expression.shape[-1],
        "no_jaw_binary": compare_no_jaw(args.no_jaw, template, triangles, identity, expression)
        if args.no_jaw else {"status": "official binary not provided"},
    }
    output = {"runtime": capabilities(), "compatibility": comparison}
    rendered = json.dumps(output, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "backend/models/flame-2023-open.npz")
    parser.add_argument("--no-jaw", type=Path, help="Trusted official flame2023_no_jaw.pkl, if available.")
    parser.add_argument("--output", type=Path)
    main(parser.parse_args())
