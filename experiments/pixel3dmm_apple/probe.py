"""Run the upstream DINO predictor graph with random weights and synthetic RGB only."""

import argparse
import ast
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import sys
from time import perf_counter
from types import ModuleType, SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import timm
import torch
from torchvision.transforms import Normalize


def load_upstream_module(upstream):
    sys.path.insert(0, str(upstream / "src"))
    path = upstream / "src/pixel3dmm/lightning/p3dmm_network.py"
    source = ast.parse(path.read_text(), filename=str(path))
    # Stand in for Lightning's training base. The tested forward uses nn.Module only.
    source.body = [
        stmt for stmt in source.body
        if not (isinstance(stmt, ast.Import) and
                any(alias.name == "pytorch_lightning" for alias in stmt.names))
    ]
    module = ModuleType("pixel3dmm_apple_network")
    module.L = SimpleNamespace(LightningModule=torch.nn.Module)
    sys.modules[module.__name__] = module
    exec(compile(source, str(path), "exec"), module.__dict__)

    def build_dino(name):
        model = timm.create_model(name, pretrained=False, dynamic_img_size=True)
        config = timm.data.resolve_model_data_config(model)
        return model, Normalize(config["mean"], config["std"])

    module.DinoWrapper._build_dino = staticmethod(build_dino)
    return module


def load_network(upstream, prediction):
    module = load_upstream_module(upstream)
    cfg = OmegaConf.load(upstream / "configs/base.yaml")
    cfg.model.prediction_type = prediction
    # The published CLI feeds RGB and a mask only. The base training YAML enables
    # an extra UV input branch. The unavailable checkpoint's own cfg is unknown.
    cfg.model.use_uv_enc = False
    return module.Network(cfg).eval(), str(cfg.model.encoder_backbone)


class MirrorPrediction(torch.nn.Module):
    def __init__(self, model, prediction):
        super().__init__()
        self.model = model
        self.prediction = prediction

    def forward(self, rgb, mask):
        original, _ = self.model({"tar_rgb": rgb, "tar_msk": mask})
        mirrored, _ = self.model({"tar_rgb": rgb.flip(3), "tar_msk": mask.flip(3)})
        mirrored = mirrored[self.prediction].flip(4)
        first = -mirrored[:, :, :1]
        if self.prediction == "uv_map":
            first = first + 2 * 0.0075
        result = (original[self.prediction] + torch.cat((first, mirrored[:, :, 1:]), dim=2)) / 2
        if self.prediction == "uv_map":
            return ((result + 1) / 2).clamp(0, 1)
        return torch.nn.functional.normalize(result, dim=2)


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()


def report_rss_mib():
    unit = 1024 if sys.platform != "darwin" else 1
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 2**20


def run(args):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS unavailable")
    model, backbone = load_network(args.upstream, args.prediction)
    wrapper = MirrorPrediction(model, args.prediction).to(args.device)
    rgb = torch.rand(1, 1, 512, 512, 3).to(args.device)
    mask = torch.ones(1, 1, 512, 512, dtype=torch.long, device=args.device)
    timings = []
    with torch.inference_mode():
        for _ in range(args.repeats + 1):
            synchronize(args.device)
            start = perf_counter()
            result = wrapper(rgb, mask)
            synchronize(args.device)
            timings.append((perf_counter() - start) * 1000)
    expected_channels = 2 if args.prediction == "uv_map" else 3
    output = result.cpu().numpy()
    if output.shape != (1, 1, expected_channels, 512, 512) or not np.isfinite(output).all():
        raise RuntimeError(f"Invalid output for {args.prediction}: {output.shape}")

    stats = {
        "status": "untrained_architecture_only",
        "prediction": args.prediction,
        "device": args.device,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "timm": importlib.metadata.version("timm"),
        "mps_cpu_fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "backbone": backbone,
        "parameters": sum(param.numel() for param in model.parameters()),
        "output_shape": list(output.shape),
        "first_ms": round(timings[0], 2),
        "warm_ms": [round(value, 2) for value in timings[1:]],
        "median_warm_ms": round(statistics.median(timings[1:]), 2),
        "peak_process_rss_mib": round(report_rss_mib(), 2),
    }
    if args.device == "mps":
        stats.update(
            mps_device=torch.backends.mps.get_name(),
            mps_recommended_mib=round(torch.mps.recommended_max_memory() / 2**20, 2),
            mps_live_allocated_mib=round(torch.mps.current_allocated_memory() / 2**20, 2),
            mps_driver_allocated_mib=round(torch.mps.driver_allocated_memory() / 2**20, 2),
        )
    if args.output:
        json_path = args.output.with_suffix(".json")
        json_path.write_text(json.dumps(stats, indent=2) + "\n")
        np.save(args.output.with_suffix(".npy"), output, allow_pickle=False)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], required=True)
    parser.add_argument("--prediction", choices=["uv_map", "normals"], required=True)
    parser.add_argument("--repeats", type=int, default=3, choices=range(1, 21))
    parser.add_argument("--output", type=Path, help="Synthetic test output prefix in a local folder.")
    run(parser.parse_args())
