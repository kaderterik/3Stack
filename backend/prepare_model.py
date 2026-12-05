"""Convert FLAME 2023 Open and its 105-point MediaPipe embedding to numeric arrays."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend" / "tools"))
from prepare_flame import read_pickle, unpack_array


def prepare(model_path, embedding_path, target):
    model = read_pickle(model_path)
    template = unpack_array(model["v_template"])
    basis = unpack_array(model["shapedirs"])
    triangles = unpack_array(model["f"])
    with np.load(embedding_path, allow_pickle=False) as data:
        faces = data["lmk_face_idx"].reshape(-1)
        weights = data["lmk_b_coords"]
        indices = data["landmark_indices"].reshape(-1)
    if template.shape != (5023, 3) or basis.shape != (5023, 3, 400) or triangles.shape != (9976, 3):
        raise ValueError("FLAME 2023 Open data has unexpected dimensions.")
    if (faces.shape != (105,) or indices.shape != (105,) or weights.shape != (105, 3)
        or not np.allclose(weights.sum(axis=1), 1, atol=0.005) or len(np.unique(indices)) != 105):
        raise ValueError("The official 105-point MediaPipe embedding is required.")
    for array, limit in ((triangles, len(template)), (faces, len(triangles)), (indices, 468)):
        if not np.issubdtype(array.dtype, np.integer) or array.min() < 0 or array.max() >= limit:
            raise ValueError("The model or landmark mapping contains an invalid index.")
    if not all(np.isfinite(array).all() for array in (template, basis, weights)):
        raise ValueError("Non-finite model data.")
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target, template=template.astype(np.float32), identity=basis[:, :, :100].astype(np.float32),
        expression=basis[:, :, 300:340].astype(np.float32), triangles=triangles.astype(np.int32),
        anchor_vertices=triangles[faces].astype(np.int32), anchor_weights=weights.astype(np.float32),
        source_indices=indices.astype(np.int32),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("embedding", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("models") / "flame-2023-open.npz")
    args = parser.parse_args()
    prepare(args.model, args.embedding, args.output)
    print(args.output)
