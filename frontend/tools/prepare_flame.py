"""Convert the official FLAME 2023 Open model and static landmarks for the browser."""

import argparse
import importlib
import pickle
import struct
import tempfile
from pathlib import Path

import numpy as np


class LegacyCh:
    """Store the numeric state of a legacy Chumpy value without running Chumpy."""

    def __setstate__(self, state):
        self.value = state.get("x")


class FlameUnpickler(pickle.Unpickler):
    NUMPY_CORE = {"numpy.core.multiarray", "numpy._core.multiarray"}
    SPARSE = {
        "scipy.sparse.csc", "scipy.sparse._csc", "scipy.sparse.csr", "scipy.sparse._csr",
        "scipy.sparse.coo", "scipy.sparse._coo",
    }

    def find_class(self, module, name):
        if module == "chumpy.ch" and name == "Ch":
            return LegacyCh
        if module in self.NUMPY_CORE and name in {"_reconstruct", "scalar"}:
            return getattr(importlib.import_module("numpy.core.multiarray"), name)
        if module in {"numpy.core.numeric", "numpy._core.numeric"} and name == "_frombuffer":
            return getattr(importlib.import_module("numpy.core.numeric"), name)
        if module in self.SPARSE and name in {"csc_matrix", "csr_matrix", "coo_matrix"}:
            return getattr(importlib.import_module("scipy.sparse"), name)
        if (module, name) in {
            ("numpy", "ndarray"), ("numpy", "dtype"), ("_codecs", "encode"),
            ("builtins", "slice"), ("__builtin__", "slice"),
            ("builtins", "set"), ("__builtin__", "set"),
            ("builtins", "bytes"), ("__builtin__", "bytes"),
            ("collections", "OrderedDict"),
        }:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unsupported FLAME pickle field: {module}.{name}")


def read_pickle(path):
    if path.stat().st_size > 120 * 1024 * 1024:
        raise ValueError(f"Unexpected file size: {path}")
    with path.open("rb") as source:
        return FlameUnpickler(source, encoding="latin1").load()


def unpack_array(field):
    return np.asarray(field.value if isinstance(field, LegacyCh) else field)


def write_bundle(model_file, embedding_file, output):
    model = read_pickle(model_file)
    template = unpack_array(model["v_template"])
    basis = unpack_array(model["shapedirs"])
    faces = unpack_array(model["f"])
    if template.shape != (5023, 3) or basis.ndim != 3 or basis.shape[:2] != template.shape or basis.shape[2] < 300:
        raise ValueError("Expected the official FLAME 2023 Open template and identity basis.")
    if faces.ndim != 2 or faces.shape[1] != 3 or not 9000 <= len(faces) <= 11000:
        raise ValueError("Unexpected FLAME topology.")
    if not np.issubdtype(faces.dtype, np.integer) or np.min(faces) < 0 or np.max(faces) >= len(template):
        raise ValueError("An FLAME triangle points outside the template.")

    if embedding_file.suffix == ".npz":
        with np.load(embedding_file, allow_pickle=False) as archive:
            embedding = dict(archive)
    else:
        embedding = read_pickle(embedding_file)
    face_ids = np.asarray(embedding.get("lmk_face_idx", embedding.get("static_lmk_faces_idx"))).reshape(-1)
    weights = np.asarray(embedding.get("lmk_b_coords", embedding.get("static_lmk_bary_coords")))
    source_indices = embedding.get("landmark_indices")
    if weights.shape != (len(face_ids), 3):
        raise ValueError("The FLAME landmark weights must match the landmark triangles.")
    if source_indices is None:
        if len(face_ids) not in (51, 68):
            raise ValueError("Expected the official 51-point, 68-point or MediaPipe FLAME landmark embedding.")
        # The first 17 landmarks of the 68-point embedding track the jaw silhouette.
        face_ids = face_ids[-51:]
        weights = weights[-51:]
    else:
        source_indices = np.asarray(source_indices).reshape(-1)
        if len(source_indices) != 105 or len(face_ids) != 105 or not np.issubdtype(source_indices.dtype, np.integer):
            raise ValueError("Expected the official 105-point MediaPipe landmark embedding.")
        if np.min(source_indices) < 0 or np.max(source_indices) >= 468 or len(np.unique(source_indices)) != len(source_indices):
            raise ValueError("Invalid MediaPipe landmark indices.")
    if not np.issubdtype(face_ids.dtype, np.integer) or np.min(face_ids) < 0 or np.max(face_ids) >= len(faces):
        raise ValueError("A static landmark points outside the FLAME topology.")
    if not np.isfinite(weights).all() or not np.allclose(weights.sum(axis=1), 1, atol=0.005):
        raise ValueError("Invalid landmark barycentric weights.")

    basis = basis[:, :, :64]
    if not np.isfinite(template).all() or not np.isfinite(basis).all():
        raise ValueError("The FLAME model has non-finite data.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", suffix=".tmp", delete=False) as target:
        temp = Path(target.name)
    try:
        with temp.open("wb") as target:
            magic = b"3SFLAME2" if source_indices is not None else b"3SFLAME1"
            target.write(struct.pack("<8s4I", magic, len(template), len(faces), basis.shape[2], len(face_ids)))
            for values, dtype in [
                (template, "<f4"), (basis, "<f4"), (faces, "<u4"),
                (face_ids, "<u4"), (weights, "<f4"),
            ]:
                target.write(np.asarray(values, dtype=dtype).tobytes())
            if source_indices is not None:
                target.write(np.asarray(source_indices, dtype="<u4").tobytes())
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Official flame2023_Open.pkl")
    parser.add_argument("embedding", type=Path, help="Official MediaPipe embedding (.npz) or static FLAME embedding")
    parser.add_argument("--output", type=Path, default=Path("public/models/flame-2023-open.bin"))
    args = parser.parse_args()
    write_bundle(args.model, args.embedding, args.output)
    print(f"FLAME 2023 Open browser bundle: {args.output}")
