"""Launch the isolated official CUDA experiment from three locally preprocessed views."""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter


TRACKING_OPTIONS = (
    "iters=100", "global_iters=1500", "batch_size=3", "num_views=1", "global_camera=False",
    "include_neck=False", "w_exp=0.1", "use_mouth_lmk=False", "w_shape=0.01",
    "w_shape_general=0.001", "normal_super=2000.0", "sil_super=1000.0",
    "use_flame2023=True", "ignore_mica=True", "is_discontinuous=True",
)


def commands(sequence):
    return [
        ("uv", ["scripts/network_inference.py", "model.prediction_type=uv_map", f"video_name={sequence}"]),
        ("normals", ["scripts/network_inference.py", "model.prediction_type=normals", f"video_name={sequence}"]),
        ("fit", ["scripts/track.py", f"video_name={sequence}", *TRACKING_OPTIONS]),
    ]


def initialize_inputs(upstream, preprocessed, sequence):
    import numpy as np

    data = preprocessed / sequence
    required_frames = {f"{i:05d}" for i in range(3)}
    crops = list((data / "cropped").iterdir())
    if (len(crops) != 3 or {p.stem for p in crops} != required_frames
        or not all(p.is_file() and p.suffix in {".jpg", ".png"} for p in crops)):
        raise ValueError("Expected exactly three cropped views numbered 00000 to 00002.")
    for stem in required_frames:
        for expected in (data / "seg_og" / f"{stem}.png", data / "PIPnet_landmarks" / f"{stem}.npy"):
            if not expected.is_file():
                raise FileNotFoundError(expected)

    flame = upstream / "src/pixel3dmm/preprocessing/MICA/data"
    required = [
        flame / "FLAME2023/flame2023_no_jaw.pkl",
        flame / "FLAME2020/landmark_embedding.npy",
        flame / "FLAME2020/FLAME_masks/FLAME_masks.pkl",
    ]
    for expected in required:
        if not expected.is_file():
            raise FileNotFoundError(expected)
    for name in ("uv", "normals"):
        checkpoint = upstream / "pretrained_weights" / f"{name}.ckpt"
        if not checkpoint.is_file() or checkpoint.stat().st_size < 1_000_000:
            raise ValueError(f"Missing or incomplete official checkpoint: {checkpoint}")
        with checkpoint.open("rb") as stream:
            if stream.read(4) != b"PK\x03\x04":
                raise ValueError(f"Expected a PyTorch ZIP checkpoint: {checkpoint}")

    # Upstream read_data requires identity.npy even when create_parameters replaces it with zeros.
    # Supply that explicit neutral prior without executing or installing MICA.
    mica_dir = data / "mica"
    neutral = mica_dir / "zero-prior" / "identity.npy"
    if mica_dir.exists() and any(entry.name != "zero-prior" for entry in mica_dir.iterdir()):
        raise ValueError("Use a fresh experiment sequence for the zero identity prior.")
    neutral.parent.mkdir(parents=True, exist_ok=True)
    np.save(neutral, np.zeros(300, dtype=np.float32))


def run(args):
    stages = commands(args.sequence)
    if args.print_plan:
        print(json.dumps(stages, indent=2))
        return
    if platform.system() != "Linux":
        raise SystemExit("Pixel3DMM experiment requires a Linux NVIDIA CUDA host.")
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA allocation unavailable. DINO inference and rasterization were not run.")
    torch.empty(1, device="cuda")

    initialize_inputs(args.upstream, args.preprocessed, args.sequence)
    args.output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PIXEL3DMM_CODE_BASE": str(args.upstream),
           "PIXEL3DMM_PREPROCESSED_DATA": str(args.preprocessed),
           "PIXEL3DMM_TRACKING_OUTPUT": str(args.output) + "/", "HF_HUB_OFFLINE": "1",
           "WANDB_MODE": "disabled"}
    timings = {}
    tracker_output = args.output / f"{args.sequence}_nV1_noPho_noMICA_uv2000.0_n2000.0"
    if tracker_output.exists() or (args.preprocessed / args.sequence / "p3dmm").exists():
        raise FileExistsError("Use a fresh sequence or a new experiment directory to avoid cached predictions.")
    for name, command in stages:
        start = perf_counter()
        subprocess.run([sys.executable, *command], cwd=args.upstream, env=env, check=True)
        timings[name] = perf_counter() - start
        if name in ("uv", "normals"):
            prediction = "uv_map" if name == "uv" else name
            folder = args.preprocessed / args.sequence / "p3dmm" / prediction
            for frame in range(3):
                path = folder / f"{frame:05d}.png"
                if not path.is_file() or path.stat().st_size == 0:
                    raise FileNotFoundError(f"Official inference produced no map for {path}")
    expected = [tracker_output / "mesh" / "canonical.ply"]
    expected.extend(tracker_output / "checkpoint" / f"{i:05d}.frame" for i in range(3))
    for path in expected:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Official tracker produced no result for {path}")
    (args.output / f"{args.sequence}-timings.json").write_text(json.dumps(timings, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "preprocessed", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--print-plan", action="store_true")
    options = parser.parse_args()
    if not options.sequence or any(not (c.isascii() and (c.isalnum() or c in "_-")) for c in options.sequence):
        parser.error("--sequence must be a single safe folder name.")
    run(options)
