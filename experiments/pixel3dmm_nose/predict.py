"""Run the two verified Pixel3DMM checkpoints without the CUDA tracker."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter
from collections import defaultdict
from typing import Any

import numpy as np
from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode
from PIL import Image
import torch
from torch.nn.functional import normalize

from experiments.pixel3dmm_apple.probe import load_upstream_module

CHECKPOINTS = {
    "uv_map": ("uv.ckpt", "dff9d73feec47914b704759f57ebffb8c58d2aef550b426013fe31eae21707b8"),
    "normals": ("normals.ckpt", "e856799d55db54c7537c8ee3c5a4938c13cc0b24082ce7e4e7f35f0d0f0e28da"),
}


def load_pretrained(upstream, weights, head, device):
    name, checksum = CHECKPOINTS[head]
    path = weights / name
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch for {path}")
    allowed = [DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode, Any, defaultdict, dict, list, int]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    cfg = checkpoint["hyper_parameters"]["cfg"]
    model_cfg = cfg.model
    if (list(model_cfg.prediction_type) != [head] or model_cfg.feature_map_type != "DINO"
            or model_cfg.get("use_uv_enc", False) or model_cfg.use_plucker or model_cfg.get("prior_input", False)
            or model_cfg.get("n_facial_components", 0)):
        raise ValueError(f"Checkpoint configuration requires a different predictor: {model_cfg}")
    params = {key.removeprefix("net."): value
              for key, value in checkpoint["state_dict"].items() if key.startswith("net.")}
    network = load_upstream_module(upstream).Network(cfg)
    # The older normal checkpoint predates these modules. Its RGB-only
    # configuration skips the UV-encoder branch in the released forward.
    absent_inactive = []
    for module in ("dir_norm_uv", "uv_enc_mlp"):
        if not any(key.startswith(f"{module}.") for key in params):
            delattr(network, module)
            absent_inactive.append(module)
    network.load_state_dict(params, strict=True)
    stats = {"sha256": checksum, "bytes": path.stat().st_size,
             "epoch": checkpoint["epoch"], "step": checkpoint["global_step"],
             "parameters": sum(parameter.numel() for parameter in network.parameters()),
             "configuration": OmegaConf.to_container(model_cfg, resolve=True),
             "absent_inactive_modules": absent_inactive}
    return network.eval().to(device), stats


def predict(network, head, rgb, mask):
    raw, _ = network({"tar_rgb": rgb, "tar_msk": mask})
    flip, _ = network({"tar_rgb": rgb.flip(3), "tar_msk": mask.flip(3)})
    raw = raw[head][0, 0]
    flip = flip[head][0, 0].flip(-1)
    flip = torch.cat((-flip[:1], flip[1:]))
    if head == "uv_map":
        flip[0] += 2 * .0075
        value = ((raw + flip) / 4 + .5).clamp(0, 1)
        disagreement = (raw - flip).norm(dim=0) / 2
    else:
        value = normalize((raw + flip) / 2, dim=0)
        value = torch.stack((value[0], -value[2], -value[1]))
        disagreement = (normalize(raw, dim=0) - normalize(flip, dim=0)).norm(dim=0)
    return value.permute(1, 2, 0), disagreement


def run(args):
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable.")
    network, stats = load_pretrained(args.upstream, args.weights, args.head, device)
    entries = sorted(args.cases.glob("*/input-*.png"))
    if not entries:
        raise ValueError(f"No prepared inputs in {args.cases}")
    timings = []
    with torch.inference_mode():
        for image in entries:
            rgb = np.asarray(Image.open(image).convert("RGB"), dtype=np.float32) / 255.
            valid = np.asarray(Image.open(image.with_name(image.name.replace("input-", "mask-")))) > 0
            x = torch.from_numpy(rgb)[None, None].to(device)
            m = torch.from_numpy(valid.astype(np.int64))[None, None].to(device)
            if device.type == "mps":
                torch.mps.synchronize()
            start = perf_counter()
            output, disagreement = predict(network, args.head, x, m)
            if device.type == "mps":
                torch.mps.synchronize()
            timings.append({"case": image.parent.name, "view": image.stem, "ms": (perf_counter() - start) * 1000})
            output, disagreement = output.cpu().numpy(), disagreement.cpu().numpy()
            if not np.isfinite(output).all() or not np.isfinite(disagreement).all():
                raise RuntimeError(f"Non-finite {args.head} output on {image}")
            np.savez_compressed(image.with_name(f"{args.head}-{image.stem[6:]}.npz"),
                                values=output, disagreement=disagreement)
            if args.head == "uv_map":
                color = np.dstack((output, np.zeros(valid.shape, dtype=np.float32)))
            else:
                color = output / 2 + .5
            color = np.uint8(np.rint(np.clip(color, 0, 1) * 255))
            color[~valid] = 0
            Image.fromarray(color).save(image.with_name(f"{args.head}-{image.stem[6:]}.png"))
    stats.update(device=str(device), torch=torch.__version__, crop_count=len(entries), timing=timings,
                 peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    if device.type == "mps":
        stats.update(mps_live_mib=torch.mps.current_allocated_memory() / 2**20,
                     mps_driver_mib=torch.mps.driver_allocated_memory() / 2**20)
    (args.cases.parent / f"{args.head}-inference.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({key: value for key, value in stats.items() if key != "timing"}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--head", choices=CHECKPOINTS, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    run(parser.parse_args())
