"""Export a synthetic, untrained 512px single-pass predictor for runtime comparison."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from probe import load_network


class SinglePass(torch.nn.Module):
    def __init__(self, network, prediction):
        super().__init__()
        self.network = network
        self.prediction = prediction

    def forward(self, rgb):
        mask = torch.ones_like(rgb[..., 0], dtype=torch.long)
        return self.network({"tar_rgb": rgb, "tar_msk": mask})[0][self.prediction]


def run_onnx(model, rgb, expected, folder, prediction):
    import onnxruntime as ort

    path = folder / f"{prediction}.onnx"
    torch.onnx.export(model, (rgb,), path, input_names=["rgb"], output_names=["prediction"],
                      opset_version=18, dynamo=False)
    choices = [["CPUExecutionProvider"]]
    if "CoreMLExecutionProvider" in ort.get_available_providers():
        choices.append([
            ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
            "CPUExecutionProvider",
        ])
    summaries = []
    for providers in choices:
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 4
        settings.enable_profiling = True
        settings.profile_file_prefix = str(folder / f"{prediction}-ort")
        session = ort.InferenceSession(str(path), sess_options=settings, providers=providers)
        start = perf_counter()
        actual, = session.run(None, {"rgb": rgb.numpy()})
        elapsed = perf_counter() - start
        profile = Path(session.end_profiling())
        selectors = {}
        for event in json.loads(profile.read_text()):
            provider = event.get("args", {}).get("provider")
            if event.get("cat") == "Node" and provider:
                selectors[provider] = selectors.get(provider, 0) + 1
        error = np.abs(expected - actual)
        summaries.append({
            "session_providers": session.get_providers(), "profile_node_counts": selectors,
            "first_pass_ms": elapsed * 1000, "mae": float(error.mean()), "max_error": float(error.max()),
        })
    return {"onnx_bytes": path.stat().st_size, "sessions": summaries}


def save_trace(model, rgb, expected, folder, prediction):
    traced = torch.jit.freeze(torch.jit.trace(model, rgb, check_trace=False))
    trace_path = folder / f"{prediction}.torchscript.pt"
    traced.save(str(trace_path))
    rgb.numpy().tofile(folder / f"{prediction}-rgb-f32.bin")
    expected.tofile(folder / f"{prediction}-expected-f32.bin")
    return {"trace_saved": str(trace_path)}


def run_coreml(model, rgb, expected, folder, prediction):
    import coremltools as ct

    trace = save_trace(model, rgb, expected, folder, prediction)
    traced = torch.jit.load(trace["trace_saved"], map_location="cpu").eval()
    converted = ct.convert(traced, inputs=[ct.TensorType(name="rgb", shape=rgb.shape)],
                           minimum_deployment_target=ct.target.macOS14,
                           compute_precision=ct.precision.FLOAT32, skip_model_load=True)
    package = folder / f"{prediction}.mlpackage"
    converted.save(str(package))
    return {"coremltools": ct.__version__, "package_saved": str(package)}


def run(args):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    network, _ = load_network(args.upstream, args.prediction)
    model = SinglePass(network, args.prediction).eval()
    rgb = torch.rand(1, 1, 512, 512, 3)
    with torch.no_grad():
        dynamic = model(rgb)
        if not args.keep_dynamic:
            # Resolve the constant positional grid once. The upstream input is always 512px.
            backbone = network.img_encoder.model
            backbone.set_input_size(img_size=(512, 512))
            backbone.dynamic_img_size = False
            backbone.patch_embed.flatten = True
            torch.testing.assert_close(model(rgb), dynamic, rtol=1e-5, atol=1e-6)
        converter = {"onnx": run_onnx, "coreml": run_coreml, "torchscript": save_trace}[args.format]
        print(json.dumps(converter(model, rgb, dynamic.numpy(), args.folder, args.prediction), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--format", choices=["onnx", "coreml", "torchscript"], required=True)
    parser.add_argument("--prediction", choices=["uv_map", "normals"], required=True)
    parser.add_argument("--keep-dynamic", action="store_true", help="Leave position resizing inside the graph.")
    run(parser.parse_args())
