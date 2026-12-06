"""Run the official VGGT triplet heads with explicit MPS/FP32 precision boundaries."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

CHECKSUM = "d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0"


def prepare(case, size):
    metadata = json.loads((case/"observations.json").read_text())["views"]
    if len(metadata) != 3:
        raise ValueError("Exactly three views are required")
    images, boxes = [], []
    for i, view in enumerate(metadata):
        image = Image.open(case/f"source-{i}.png").convert("RGB")
        rgb = np.asarray(image)
        foreground = (np.max(np.abs(rgb.astype(np.int16)-rgb[0,0]), axis=2)>15)
        foreground[int((view["landmarks"][152][1]+.025)*image.height):] = False
        y,x = np.nonzero(foreground)
        if not len(x):
            raise ValueError("Empty synthetic subject bounds")
        span = int(np.ceil(1.22 * max(np.ptp(x),np.ptp(y))))
        left = int(np.rint((x.min()+x.max()-span)/2))
        top = int(np.rint((y.min()+y.max()-span)/2))
        box = (left,top,left+span,top+span)
        images.append(np.asarray(image.crop(box).resize((size,size),Image.Resampling.BICUBIC)))
        boxes.append(box)
    return np.stack(images),np.asarray(boxes)


def run(args):
    if args.size % 14:
        raise ValueError("Image size must be divisible by 14")
    sys.path.insert(0,str(args.upstream))
    from vggt.models.vggt import VGGT
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    torch.set_num_threads(4)
    device = torch.device("mps")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    with args.checkpoint.open("rb") as handle:
        if hashlib.file_digest(handle,"sha256").hexdigest() != CHECKSUM:
            raise ValueError("Official checkpoint checksum mismatch")
    state = torch.load(args.checkpoint,weights_only=True,map_location="cpu",mmap=True)
    print("Verified official checkpoint", flush=True)
    network = VGGT(enable_track=False)
    network.load_state_dict({k:v for k,v in state.items() if not k.startswith("track_head.")},strict=True,assign=True)
    del state
    network.eval()
    network.aggregator.to(device=device,dtype=torch.float16)
    for head in (network.camera_head,network.depth_head,network.point_head):
        head.to(device=device,dtype=torch.float32)
    rgb,boxes = prepare(args.case,args.size)
    images = torch.from_numpy(rgb).to(device=device,dtype=torch.float32).permute(0,3,1,2)[None]/255
    print("Running one joint MPS triplet",flush=True)
    torch.mps.synchronize()
    start = perf_counter()
    with torch.inference_mode():
        tokens, first = network.aggregator(images.half())
        tokens = [value.float() if value is not None else None for value in tokens]
        encoded = network.camera_head(tokens)[-1]
        extrinsics,intrinsics = pose_encoding_to_extri_intri(encoded,images.shape[-2:])
        depth, depth_confidence = network.depth_head(tokens,images=images,patch_start_idx=first,frames_chunk_size=1)
        points, point_confidence = network.point_head(tokens,images=images,patch_start_idx=first,frames_chunk_size=1)
        torch.mps.synchronize()
    elapsed=perf_counter()-start
    values={key:tensor[0].detach().cpu().numpy() for key,tensor in {
        "world_to_camera":extrinsics,"intrinsics":intrinsics,"depth":depth,"depth_confidence":depth_confidence,
        "point_map":points,"point_confidence":point_confidence,
    }.items()}
    if not all(np.isfinite(value).all() for value in values.values()):
        raise RuntimeError("VGGT produced non-finite outputs")
    values["depth_points"]=unproject_depth_map_to_point_map(values["depth"],values["world_to_camera"],values["intrinsics"])
    args.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output/"predictions.npz",rgb=rgb,boxes=boxes,**values)
    stats={"device":torch.backends.mps.get_name(),"torch":torch.__version__,"checkpoint_sha256":CHECKSUM,
           "triplet_shape":list(images.shape),"mps_cpu_fallback":os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
           "duration_seconds":elapsed,
           "peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
           "mps_driver_mib_after":torch.mps.driver_allocated_memory()/2**20,
           "output_shapes":{key:list(value.shape) for key,value in values.items()}}
    (args.output/"inference.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--case",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--size",type=int,default=392)
    run(parser.parse_args())
