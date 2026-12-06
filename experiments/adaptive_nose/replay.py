"""Replay the previously published fixtures as development data only."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from backend.flame import FlameModel
from experiments.e0_validation.validate import relative_geometry
from experiments.nose_silhouette.observations import exterior_path
from .refinement import Rules, adapt


def read_old(case):
    views = [SimpleNamespace(**row) for row in json.loads((case / "observations.json").read_text())["views"]]
    images = [Image.open(case / f"source-{i}.png").convert("RGB") for i in range(3)]
    models = {m: json.loads((case / f"{m}.json").read_text()) for m in ("B", "E0")}
    return views, images, models


def detect(images, views, synthetic):
    outlines, diagnoses = [], []
    for i, (photo, view) in enumerate(zip(images, views)):
        values = np.asarray(photo, dtype=np.float32) / 255
        line, reason = exterior_path(values, view.landmarks, i, backdrop=values[0, 0] if synthetic else None)
        if line is not None:
            outlines.append(line)
        diagnoses.append(reason)
    return outlines, diagnoses


def run(args):
    torch.set_num_threads(2)
    model = FlameModel.load(args.model)
    rules = Rules(**json.loads(args.policy.read_text())) if args.policy else Rules()
    args.output.mkdir(parents=True, exist_ok=True)
    scores = {}
    for directory in sorted(args.cases.iterdir()):
        if not (directory / "reference.npz").is_file():
            continue
        if args.case and directory.name not in args.case:
            continue
        views, images, models = read_old(directory)
        with np.load(directory / "reference.npz", allow_pickle=False) as file:
            exact = file["neutral"]
        curves, reasons = detect(images, views, True)
        start = perf_counter()
        predictions, evidence = adapt(model, views, models["B"], curves, rules)
        scores[directory.name] = {"scores": {name: relative_geometry(model,np.asarray(result["positions"]),exact)
                                             for name,result in {**models,"ANR":predictions}.items()},
                                  "evidence":evidence, "outline_detection":reasons, "seconds":perf_counter()-start}
        short = [(name, data["accepted"], round(data.get("requested_depth_step",0)*1000,2),
                  data.get("reason")) for name,data in evidence["regions"].items() if name in ("bridge","dorsum","hump")]
        print(directory.name, short, flush=True)
    (args.output / "development.json").write_text(json.dumps(scores,indent=2,allow_nan=False)+"\n")
    metrics = ("dorsum_shape_rms_after_chord","hump_height_absolute_error","nasal_vertex_rms")
    print({name:{key:median(row["scores"][name][key] for row in scores.values()) for key in metrics}
           for name in ("B","E0","ANR")}, flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--cases",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--policy",type=Path)
    parser.add_argument("--case",action="append")
    run(parser.parse_args())
