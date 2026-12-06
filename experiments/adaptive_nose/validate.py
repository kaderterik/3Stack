"""Independent synthetic validation and two local real triplet comparisons."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from backend.flame import FlameModel, exp_rotation, fit, project
from experiments.e0_validation.review import surface_scope
from experiments.e0_validation.validate import CATEGORIES, INPUT_ANGLES, AUDIT_ANGLES, relative_geometry, snapshots
from experiments.nose_45.analysis import anchor, camera_with_delta
from experiments.nose_45.render import board, project_camera, raster
from experiments.nose_d.camera import estimate_cameras
from experiments.nose_d.correspondence import nose_crops
from experiments.nose_silhouette.evaluate import contour_metrics
from experiments.nose_silhouette.refine import build_result, intersecting_pairs, mesh_edges, nasal_window, valid_mesh
from experiments.pixel3dmm_nose.evaluate import centerline
from experiments.pixel3dmm_nose.refine import refine as e0_fit
from .refinement import LOWER_LANDMARKS, Rules, adapt, torch_frames
from .replay import detect, read_old


def novel_shape(model, neutral, kind, variation):
    """New radial deformations and identity/camera parameters, distinct from E0 development cases."""
    by_id = dict(zip(model.ids,anchor(neutral,model)))
    top, bottom = by_id[168], by_id[4]
    t = (neutral[:,1]-bottom[1]) / (top[1]-bottom[1])
    center = bottom[0] + t*(top[0]-bottom[0])
    width = np.exp(-((neutral[:,0]-center)/.011)**2)
    guards = nasal_window(model.template.numpy())
    sign = 1 - 2*variation
    scale = (.83,1.15)[variation]
    offset = np.zeros_like(neutral)

    def gaussian(mark, radius):
        return np.exp(-.5*np.square((neutral-by_id[mark])/radius).sum(axis=1))

    def ridge(peak, spread):
        return np.exp(-.5*((t-peak)/spread)**2)*width

    if kind == "arched":
        offset[:,2] = scale * (.0088*ridge(.49+.09*variation,.15) + .0016*ridge(.65,.19))
    elif kind == "straight":
        u = np.linspace(.12,.88,51)
        track = bottom[:2]+np.outer(u,top[:2]-bottom[:2])
        actual = centerline(neutral,model.triangles,track)
        line = np.linspace(actual[0],actual[-1],len(u))
        offset[:,2] = np.interp(t,u,line-actual,left=0.,right=0.) * width
    elif kind == "crooked":
        offset[:,0] = scale*sign*(.0052*ridge(.63,.18) - .003*ridge(.25,.18))
        offset[:,2] = .0014*ridge(.58,.16)
    elif kind == "asymmetric":
        dominant = (327,98)[variation]
        offset[:,2] = scale*(.0063*gaussian(dominant,[.006,.007,.010])-.0010*ridge(.41,.24))
        offset[:,1] = sign*.0025*gaussian(dominant,[.008,.009,.013])
    elif kind == "wide":
        for node in (98,327):
            offset[:,0] += np.sign(by_id[node][0])*scale*.0052*gaussian(node,[.008,.009,.011])
        offset[:,2] = -.0022*gaussian(2,[.010,.008,.011])
    elif kind == "upturned":
        offset[:,1] = scale*.006*gaussian(4,[.010,.012,.015])
        offset[:,2] = .0045*gaussian(4,[.010,.010,.012])-.0025*ridge(.33,.18)
    else:
        raise ValueError(kind)
    return guards[:,None]*offset


def heldout_fixture(model, category, variation):
    seed = 218931 + 41*CATEGORIES.index(category) + variation*7
    rng = np.random.default_rng(seed)
    beta = np.zeros(model.identity.shape[-1],np.float32)
    beta[5:17] = rng.normal(0,.54,12)
    beta[:3] = rng.normal(0,.32,3)
    neutral = model.template.numpy() + model.identity.numpy() @ beta
    delta = novel_shape(model,neutral,category,variation)
    support = nasal_window(model.template.numpy())>0
    original_crossings = intersecting_pairs(neutral,model.triangles,support)
    for fraction in (1.,.75,.5):
        truth = np.asarray(neutral+fraction*delta,dtype=np.float32)
        topology = valid_mesh(neutral,truth,model.triangles,support,original_crossings)
        if not (topology["new_crossings"] or topology["flipped_or_degenerate"]):
            break
    else:
        raise ValueError(f"Invalid held-out reference {category}-{variation}")
    angles = torch.deg2rad(torch.tensor(INPUT_ANGLES,dtype=torch.float32))
    rotation = exp_rotation(torch.stack((angles*0,angles,angles*0),dim=1))
    scale = torch.tensor(rng.uniform(1.16,1.37,3),dtype=torch.float32)
    distance = torch.tensor(rng.uniform(.58,.73,3),dtype=torch.float32)
    offset = torch.tensor(rng.uniform(-.018,.018,(3,2)),dtype=torch.float32)
    expression = np.zeros((3,model.expression.shape[-1]),dtype=np.float32)
    expression[:,3:6] = rng.uniform(-.24,.24,(3,3))
    posed = truth[None] + np.einsum("vca,ja->jvc",model.expression.numpy(),expression)
    xy,depth = project(torch.from_numpy(posed),rotation,offset,distance,scale)
    cameras = torch.cat((xy*depth[...,None]/scale[:,None,None],depth[...,None]),dim=-1).numpy()
    size = (760,900)
    views, images = [], []
    for i,(yaw,view) in enumerate(zip(angles,cameras)):
        points = np.full((468,2),.5,np.float32)
        observed = project_camera(anchor(view,model),float(scale[i]),size)
        points[model.ids] = (observed + rng.normal(0,.38,observed.shape))/size
        views.append(SimpleNamespace(width=size[0],height=size[1],landmarks=points.tolist(),
                                     rotation=[0.,float(torch.sin(yaw/2)),0.,float(torch.cos(yaw/2))]))
        pixels = project_camera(view,float(scale[i]),size)
        grey,depth_map,_ = raster(view,pixels,model.triangles,size)
        rgb = np.asarray(grey).copy()
        visible = np.isfinite(depth_map)
        rgb[visible] = (rgb[visible,:1] * np.array([1.07,.90,.81]) + [12,10,8]).clip(0,255).astype(np.uint8)
        images.append(Image.fromarray(rgb))
    return views, images, truth, {"seed":seed,"mesh":topology,"fraction":fraction}


def geometry_scores(model, methods, truth):
    scores = {}
    for name,candidate in methods.items():
        p = np.asarray(candidate["positions"])
        scores[name] = relative_geometry(model,p,truth)
        scores[name]["regional_surface_rms"] = surface_scope(model,p,truth)
    return scores


def save_real(model, folder, baseline, methods, frames, cameras, views, images, annotations):
    tensor_frames = torch_frames(frames)
    size = [frame[3] for frame in frames]
    neutral = np.asarray(baseline["positions"])
    edges = torch.from_numpy(mesh_edges(model.triangles))
    combined, poses, measures = {}, {}, {}
    board_rows = [("Kaynak",images)]
    for name,result in methods.items():
        points = np.asarray(result["positions"])
        delta = points - neutral
        adjusted = build_result(model, baseline, torch.as_tensor(delta,dtype=torch.float32), tensor_frames)
        adjusted["metrics"] = {**adjusted["metrics"],"focal":[frame[2] for frame in frames],
                               "distance":[row["distance_model_units"] for row in cameras]}
        combined[name] = adjusted
        poses[name] = [camera_with_delta(frame,delta).tolist() for frame in frames]
        if annotations:
            value = contour_metrics(adjusted,views,annotations["points"],edges,2,annotations["side"])
            measures[name] = {key:v for key,v in value.items() if key!="prediction"}
        tiles = []
        for index, frame in enumerate(frames):
            local = np.asarray(poses[name][index])
            pixels = project_camera(local,frame[2],frame[3])
            pictured,_,_ = raster(local,pixels,model.triangles,frame[3])
            tiles.append(pictured)
        board_rows.append((name,tiles))
    (folder/"posed.json").write_text(json.dumps({"models":combined,"cameras":poses,
                                               "sizes":size,"focal":[frame[2] for frame in frames],
                                               "rotations":[frame[1].tolist() for frame in frames]}))
    labels = tuple(f"{name} {row['yaw_deg']:+.1f}°" for name,row in zip(("Ön","Sağ","Sol"),cameras))
    board(folder/"real-grey.jpg",f"{folder.name} · Kaynak perspektifinde gri mesh",
          "Her satır ölçülen kameranın aynı yaklaşımını kullanıyor.",labels,board_rows,(222,212))
    return measures


def evaluate(model, target, inputs, rules, reference=None, manual=None):
    views,images,loaded = inputs
    start = perf_counter()
    baseline = loaded["B"] if loaded is not None else fit(model,views)
    b_time = perf_counter()-start
    outlines,reasons = detect(images,views,reference is not None)
    frames,cameras = estimate_cameras(model,views,baseline)
    if loaded is None:
        old,_ = e0_fit(model,views,baseline,frames,outlines,nose_crops(model,views,frames),[],[],"control")
    else:
        old = loaded["E0"]
    start = perf_counter()
    adaptive,evidence = adapt(model,views,baseline,outlines,rules)
    elapsed = perf_counter()-start
    # Removing bilateral contour evidence must return the original B object intact.
    absent, absent_report = adapt(model,views,baseline,[],rules)
    if absent is not baseline or absent_report["accepted"]:
        raise AssertionError("No-evidence path changed B")
    before,after = (np.asarray(result["positions"]) for result in (baseline,adaptive))
    outside = nasal_window(model.template.numpy())==0
    protected = model.anchor_vertices[np.isin(model.ids,LOWER_LANDMARKS)].numpy()
    no_offnose = np.array_equal(before[outside],after[outside])
    no_lateral = np.array_equal(before[:,:2],after[:,:2])
    no_lower = np.array_equal(before[protected],after[protected])
    same_topology = np.array_equal(baseline["triangles"],adaptive["triangles"]) and before.shape==after.shape
    if not (no_offnose and no_lateral and no_lower and same_topology):
        raise RuntimeError("Adaptive geometry violated the support restriction")
    target.mkdir(parents=True,exist_ok=True)
    methods = {"B":baseline,"E0":old,"ANR":adaptive}
    if reference is not None:
        scores = geometry_scores(model,methods,reference)
        snapshots(model,methods,target,reference)
    else:
        scores = {"manual_contour_same_camera":save_real(model,target,baseline,methods,frames,cameras,views,images,manual)}
    return {"scores":scores,"evidence":evidence,"outline_detection":reasons,
            "geometry_checks":{"vertices":len(before),"topology":same_topology,"off_nose":no_offnose,
                               "lateral_and_vertical_frozen":no_lateral,"protected_anchors_frozen":no_lower,
                               "no_contour_returns_exact_B":True},
            "estimated_photo_cameras":cameras,"seconds":{"B":b_time,"ANR":elapsed}}


def decision(rows, real):
    synth = {k:v["scores"] for k,v in rows.items()}
    def med(method,key,names=tuple(synth)):
        return median(synth[name][method][key] for name in names)

    arches = [k for k in synth if k.startswith("arched-")]
    protected = [k for k in synth if k.startswith(("straight-","crooked-"))]
    gains = {k: {"E0":synth[k]["B"]["dorsum_shape_rms_after_chord"]-synth[k]["E0"]["dorsum_shape_rms_after_chord"],
                 "ANR":synth[k]["B"]["dorsum_shape_rms_after_chord"]-synth[k]["ANR"]["dorsum_shape_rms_after_chord"]}
             for k in arches}
    e0_gain = sum(row["E0"] for row in gains.values())
    anr_gain = sum(row["ANR"] for row in gains.values())
    checks = {
        "keep_half_arch_gains": e0_gain > 0 and anr_gain >= .5*e0_gain and all(g["ANR"]>0 for g in gains.values()),
        "protect_flat_and_crooked": all(synth[n]["ANR"]["dorsum_shape_rms_after_chord"]
                                        <= synth[n]["B"]["dorsum_shape_rms_after_chord"]+.00020
                                        and synth[n]["ANR"]["hump_height_absolute_error"]
                                        <= synth[n]["B"]["hump_height_absolute_error"]+.00020 for n in protected),
        "total_nasal_surface_nonregression": med("ANR","nasal_vertex_rms") <= 1.02*med("B","nasal_vertex_rms"),
        "no_tip_or_base_loss": all(
            synth[n]["ANR"]["regional_surface_rms"][region] <= synth[n]["B"]["regional_surface_rms"][region]+1e-8
            for n in synth for region in ("tip","base")),
        "mesh_invariants_all_cases": all(all(v for k,v in row["geometry_checks"].items() if k!="vertices")
                                         for row in (*rows.values(),*real.values())),
        "real_supported_reconstruction_observed": any(row["evidence"]["accepted"] for row in real.values()),
    }
    return {"integrate":all(checks.values()),"checks":checks,"arch_shape_rms_gains":gains,
            "total_arch_gain_relative_to_E0":anr_gain/e0_gain if e0_gain>0 else None}


def run(args):
    torch.set_num_threads(2)
    model = FlameModel.load(args.model)
    policy = args.policy.read_bytes()
    rules = Rules(**json.loads(policy))
    args.output.mkdir(parents=True,exist_ok=True)
    synthetic, real = {}, {}
    for category in CATEGORIES:
        for variation in (0,1):
            name = f"{category}-{variation+1}"
            print(f"Testing {name}",flush=True)
            views,images,truth,provenance = heldout_fixture(model,category,variation)
            row = evaluate(model,args.output/name,(views,images,None),rules,reference=truth)
            row["fixture"] = provenance
            synthetic[name] = row
            (args.output/name/"result.json").write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
    for index, side in enumerate((1,-1),start=1):
        name=f"real-{index}"
        old = args.real/name
        manual_path = args.manual/f"set-{index}"/"outline-points.json"
        annotations=None
        if manual_path.exists():
            annotations={"points":json.loads(manual_path.read_text()),"side":side}
        print(f"Testing {name}",flush=True)
        real[name]=evaluate(model,args.output/name,read_old(old),rules,manual=annotations)
        (args.output/name/"result.json").write_text(json.dumps(real[name],indent=2,allow_nan=False)+"\n")
    report = {"input_angles":INPUT_ANGLES,"evaluation_only_angles":AUDIT_ANGLES,
              "policy":asdict(rules),"policy_sha256":hashlib.sha256(policy).hexdigest(),
              "decision":decision(synthetic,real),"synthetic":synthetic,"real":real}
    (args.output/"validation.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report["decision"],indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--policy",type=Path,required=True)
    parser.add_argument("--real",type=Path,required=True)
    parser.add_argument("--manual",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args())
