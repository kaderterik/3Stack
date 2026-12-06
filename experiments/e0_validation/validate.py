"""Validate the frozen E0 method on held-out canonical geometry and local photos."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import torch

from backend.flame import FlameModel, NOSE, exp_rotation, fit, project
from experiments.nose_45.analysis import anchor
from experiments.nose_45.render import board, project_camera, raster
from experiments.nose_d.camera import estimate_cameras
from experiments.nose_d.correspondence import nose_crops
from experiments.nose_silhouette.evaluate import contour_metrics
from experiments.nose_silhouette.observations import exterior_path, read_photo
from experiments.nose_silhouette.refine import intersecting_pairs, mesh_edges, nasal_window, valid_mesh
from experiments.pixel3dmm.benchmark import profile_curve, rms
from experiments.pixel3dmm_nose.evaluate import centerline, dorsal_track, geometry_metrics
from experiments.pixel3dmm_nose.refine import refine

CATEGORIES = ("arched", "crooked", "asymmetric", "wide", "straight", "upturned")
INPUT_ANGLES = (0, 45, -45)
AUDIT_ANGLES = (-65, -25, 25, 65)
VIEW_NAMES = ("front", "rightOblique", "leftOblique")
PALETTE = np.array([1.03, .88, .80])


def deform(model, neutral, kind, amount, direction):
    """Generate local shapes with supports that differ from the tuning fixtures."""
    marks = anchor(neutral, model)
    location = dict(zip(model.ids, marks))
    lower, upper = location[4], location[168]
    t = (neutral[:, 1] - lower[1]) / (upper[1] - lower[1])
    center = lower[0] + t * (upper[0] - lower[0])
    z_front = neutral[:, 2] > .04
    width = np.exp(-np.square((neutral[:, 0]-center) / .010) ** 2)
    delta = np.zeros_like(neutral)

    def compact(index, radius):
        offset = (neutral - location[index]) / radius
        return np.maximum(1 - np.square(offset).sum(axis=1), 0) ** 2

    def ridge(lo, hi):
        x = np.clip((t-lo)/(hi-lo), 0, 1)
        return 16 * (x*(1-x))**2 * width

    if kind == "arched":
        delta[:, 2] = amount * (.0085*ridge(.08, .87) + .002*compact(4, [.018,.015,.021]))
    if kind == "crooked":
        delta[:, 0] = direction * amount * (.006*ridge(-.20, .88) + .004*compact(4,[.020,.016,.026]))
        delta[:, 2] = amount * .0025*ridge(.03,.70)
    if kind == "asymmetric":
        target = 98 if direction > 0 else 327
        delta[:, 2] = amount * (.006*compact(target,[.018,.014,.023]) - .003*compact(4,[.020,.016,.018]))
        delta[:, 1] = direction * amount * .003*compact(target,[.017,.013,.022])
    if kind == "wide":
        for key in (98, 327):
            delta[:, 0] += np.sign(location[key][0]-center) * amount * .009*compact(key,[.024,.020,.028])
        delta[:, 2] += amount * .0015*compact(2,[.017,.014,.024])
    if kind == "straight":
        sample_t = np.linspace(.14,.88,41)
        xy = lower[:2] + np.outer(sample_t, upper[:2]-lower[:2])
        current = centerline(neutral, model.triangles, xy)
        chord = np.linspace(current[0], current[-1], len(current))
        delta[:, 2] = np.interp(t, sample_t, chord-current, left=0, right=0) * np.minimum(width*1.18,1)
    if kind == "upturned":
        delta[:, 1] = amount * (.009*compact(4,[.024,.020,.029]) + .004*compact(2,[.011,.015,.022]))
        delta[:, 2] = amount * (.0045*compact(4,[.022,.022,.020]) - .002*compact(2,[.014,.017,.020]))
    return delta * (nasal_window(model.template.numpy()) * z_front)[:, None]


def make_fixture(model, category, version):
    category_index = CATEGORIES.index(category)
    random = np.random.default_rng(83171 + 17*category_index + version)
    shape = np.zeros(model.identity.shape[-1], dtype=np.float32)
    shape[:12] = random.normal(0, .52, size=12)
    neutral = model.template.numpy() + model.identity.numpy() @ shape
    amount = (.84, 1.10)[version]
    delta = deform(model, neutral, category, amount, 1-2*version)
    support = nasal_window(model.template.numpy()) > 0
    crossings = intersecting_pairs(neutral, model.triangles, support)
    for fraction in (1., .75, .5):
        truth = np.asarray(neutral + fraction*delta, dtype=np.float32)
        check = valid_mesh(neutral, truth, model.triangles, support, crossings)
        if not (check["flipped_or_degenerate"] or check["new_crossings"]):
            check["deformation_fraction"] = fraction
            break
    else:
        raise ValueError(f"Invalid held-out fixture {category} {version}: {check}")

    radians = torch.deg2rad(torch.tensor(INPUT_ANGLES, dtype=torch.float32))
    rotation = exp_rotation(torch.stack((radians*0, radians, radians*0), dim=1))
    shift = torch.tensor(random.uniform(-.017,.017,size=(3,2)),dtype=torch.float32)
    distance = torch.tensor(random.uniform(.56,.73,size=3),dtype=torch.float32)
    focal = torch.tensor(random.uniform(1.14,1.40,size=3),dtype=torch.float32)
    expression = np.zeros((3,model.expression.shape[-1]), dtype=np.float32)
    expression[:, :3] = random.uniform(-.20,.20,size=(3,3))
    posed = truth[None] + np.einsum("vca,ja->jvc", model.expression.numpy(), expression)
    xy, depth = project(torch.from_numpy(posed), rotation, shift, distance, focal)
    cameras = torch.cat((xy*depth[...,None]/focal[:,None,None],depth[...,None]),dim=-1).numpy()
    views, photos, truth_frames = [], [], []
    size = (720, 880)
    for i, (camera, yaw) in enumerate(zip(cameras, radians)):
        pixels = project_camera(anchor(camera, model), float(focal[i]), size)
        landmarks = np.full((468,2), .5, dtype=np.float32)
        landmarks[model.ids] = (pixels + random.normal(0, .30, size=pixels.shape)) / size
        view = SimpleNamespace(width=size[0],height=size[1],landmarks=landmarks.tolist(),
                               rotation=[0.,float(torch.sin(yaw/2)),0.,float(torch.cos(yaw/2))])
        grey, depth_map, _ = raster(camera, project_camera(camera,float(focal[i]),size),model.triangles,size)
        values = np.asarray(grey).copy()
        valid = np.isfinite(depth_map)
        values[valid] = np.rint((values[valid,:1]*PALETTE + [15,10,8]).clip(0,255)).astype(np.uint8)
        views.append(view)
        photos.append(Image.fromarray(values))
        truth_frames.append((camera, rotation[i].numpy().T, float(focal[i]), size, 0.))
    return views, photos, truth, truth_frames, check


def neutral_camera(points, degrees, *, size=(720,880), focal=1.30):
    angle = torch.tensor([[0.,np.deg2rad(degrees),0.]],dtype=torch.float32)
    rotation = exp_rotation(angle)[0].numpy().T
    p = (points @ rotation) * [1,1,-1] + [0,0,.65]
    return p, rotation, focal, size, 0.


def relative_geometry(model, points, truth):
    actual, expected = (anchor(p, model) for p in (points, truth))
    def point(source,index):
        return source[np.flatnonzero(model.ids==index)[0]]

    def values(source):
        base,tip,left,right = (point(source,i) for i in (2,4,98,327))
        bridge = point(source,168)
        mid = point(source,195)
        lateral = mid[0] - (bridge[0]+tip[0])/2
        coordinates = (tip-base, left-right)
        return {"tip_minus_base_depth": coordinates[0][2],
                "tip_minus_base_vertical": coordinates[0][1],
                "alae_width": abs(coordinates[1][0]),
                "alae_depth_asymmetry": coordinates[1][2],
                "dorsum_lateral_bend": lateral,
                "tip_relative_lateral": tip[0]-bridge[0]}
    truth_values, actual_values = values(expected), values(actual)
    report, _ = geometry_metrics(model, points, truth)
    report["shape_descriptors"] = {"reference": {k:float(v) for k,v in truth_values.items()},
                                   "result": {k:float(v) for k,v in actual_values.items()},
                                   "abs_error": {k:float(abs(actual_values[k]-v)) for k,v in truth_values.items()}}
    h = dorsal_track(model)[:,1]
    mask = np.isin(model.ids, NOSE)
    report["heldout"] = {}
    for angle in AUDIT_ANGLES:
        calc, ref = (neutral_camera(p,angle) for p in (points,truth))
        predicted, ground = (project_camera(anchor(camera,model), focal,size)
                             for camera,_,focal,size,_ in (calc,ref))
        report["heldout"][str(angle)] = {
            "reprojection_px": rms(np.linalg.norm(predicted[mask]-ground[mask],axis=1)),
            "contour_model_units": rms(profile_curve(points,model.triangles,h,np.deg2rad(angle))-
                                       profile_curve(truth,model.triangles,h,np.deg2rad(angle)))}
    return report


def camera_rows(model, result, views):
    report = []
    for view, samples, focal in zip(views, result["views"], result["metrics"]["focal"]):
        size = (view.width, view.height)
        xy, depth = np.asarray(samples)[:, :2], np.asarray(samples)[:, 2]
        centered = (xy - .5) * [1, -view.height/view.width]
        points = np.column_stack((centered*depth[:,None]/focal, depth))
        pixels = project_camera(anchor(points,model),focal,size)
        target = np.asarray(view.landmarks)[model.ids] * size
        nose = np.isin(model.ids,NOSE)
        report.append({"all_rms_px":rms(np.linalg.norm((pixels-target),axis=1)),
                       "nasal_rms_px":rms(np.linalg.norm((pixels-target)[nose],axis=1))})
    return report


def snapshots(model, methods, case, truth):
    for details in (False,True):
        rows = []
        for name,result in methods.items():
            points = np.asarray(result["positions"])
            images = []
            for angle in INPUT_ANGLES:
                camera, _, focal,size,_ = neutral_camera(points,angle)
                ix = project_camera(camera,focal,size)
                image,_,_ = raster(camera,ix,model.triangles,size)
                if details:
                    center = project_camera(anchor(neutral_camera(np.asarray(methods["B"]["positions"]),angle)[0],model),
                                            focal,size)[model.ids==4][0]
                    x,y=np.rint(center).astype(int)
                    image=image.crop((x-83,y-104,x+83,y+60))
                images.append(image)
            rows.append((name,images))
        if truth is not None:
            # In a deliberately separate row render the known neutral reference.
            images=[]
            for angle in INPUT_ANGLES:
                camera,_,focal,size,_=neutral_camera(truth,angle)
                image,_,_=raster(camera,project_camera(camera,focal,size),model.triangles,size)
                if details:
                    center=project_camera(anchor(neutral_camera(np.asarray(methods["B"]["positions"]),angle)[0],model),
                                          focal,size)[model.ids==4][0]
                    x,y=np.rint(center).astype(int)
                    image=image.crop((x-83,y-104,x+83,y+60))
                images.append(image)
            rows.insert(0,("3B referans",images))
        board(case/("gri-yakin.jpg" if details else "gri-kafa.jpg"),f"{case.name} · {('Burun yakın planı' if details else 'Dokusuz kafa')}",
              "B ve E0 için aynı nötr kamera, ölçek ve ışık.",("Ön 0°","Sağ +45°","Sol −45°"),rows,
              (238,195) if details else (225,245))


def compare(model, output, views, photos, truth, truth_frames, fixture_check, manual):
    start = perf_counter()
    baseline = fit(model,views)
    b_time = perf_counter()-start
    start = perf_counter()
    frames,cameras = estimate_cameras(model,views,baseline)
    fixed_b = {**baseline, "views": [np.column_stack((project_camera(camera,focal,size)/size,camera[:,2])).tolist()
                                    for camera,_,focal,size,_ in frames]}
    outlines,reasons=[],[]
    for i,(photo,view) in enumerate(zip(photos,views)):
        pix=np.asarray(photo,dtype=np.float32)/255
        cue, reason = exterior_path(pix,view.landmarks,i,backdrop=pix[0,0] if truth is not None else None)
        if cue is not None:
            outlines.append(cue)
        reasons.append(reason)
    crops = nose_crops(model,views,frames)
    e0,checks = refine(model,views,baseline,frames,outlines,crops,[],[],"control")
    e0["metrics"] = {**e0["metrics"], "focal": [float(frame[2]) for frame in frames],
                     "distance": [row["distance_model_units"] for row in cameras]}
    # Save the evaluated output, plus its pre-refinement camera projection for
    # texture tests and for separating fixed-camera and geometry effects.
    methods = {"B":baseline,"B-sabit":fixed_b,"E0":e0}
    e_time = perf_counter()-start
    edge_indices = torch.from_numpy(mesh_edges(model.triangles))
    scores = {}
    for name,result in methods.items():
        if name=="B-sabit":
            scores[name]={}
        else:
            scores[name]={"landmarks":camera_rows(model,result,views)}
        if truth is not None:
            scores[name]["geometry"]=relative_geometry(model,np.asarray(result["positions"]),truth)
        elif manual:
            value = contour_metrics(result,views,manual["points"],edge_indices,2,manual["side"])
            scores[name]["manual_left"]={k:v for k,v in value.items() if k!="prediction"}
    before,after=(np.asarray(methods[m]["positions"]) for m in ("B","E0"))
    support=nasal_window(model.template.numpy())>0
    same_topology=(before.shape==after.shape and np.array_equal(baseline["triangles"],e0["triangles"]))
    if not same_topology or np.max(np.abs(before[~support]-after[~support]))>1e-8:
        raise RuntimeError(f"Invalid refinement support in {output.name}")
    report={"scores":scores,"capture_camera_yaw":INPUT_ANGLES if truth is not None else None,
            "estimated_cameras":cameras,"E0":checks,"outline_detection":reasons,
            "unchanged_topology":same_topology,"outside_support_max":float(np.max(np.abs(before[~support]-after[~support]))),
            "seconds":{"B":b_time,"E0_including_camera_and_contour":e_time},"fixture_mesh":fixture_check}
    (output/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    (output/"observations.json").write_text(json.dumps({"views":[vars(v) for v in views]}))
    for name in ("B","E0"):
        (output/f"{name}.json").write_text(json.dumps(methods[name]))
    if truth is not None:
        np.savez_compressed(output/"reference.npz",neutral=truth,
                            cameras=np.stack([x[0] for x in truth_frames]),angles=np.asarray(INPUT_ANGLES))
    for i,im in enumerate(photos):
        im.save(output/f"source-{i}.png")
    snapshots(model,{"B":baseline,"E0":e0},output,truth)
    return report


def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    model=FlameModel.load(args.model)
    work=[]
    for category in CATEGORIES:
        for version in range(2):
            work.append((f"{category}-{version+1}",category,version))
    for i,_ in enumerate(args.real):
        work.append((f"real-{i+1}",None,i))
    for name,category,i in work:
        if args.case and name not in args.case:
            continue
        target=args.output/name
        target.mkdir(parents=True,exist_ok=True)
        if category:
            views,photos,truth,truth_frames,check=make_fixture(model,category,i)
            manual=None
        else:
            observations,photos_dir,manual_path,side=args.real[i]
            views=[SimpleNamespace(**v) for v in json.loads(Path(observations).read_text())["views"]]
            photos=[Image.fromarray(np.rint(read_photo(Path(photos_dir)/f"{view}-original.jpeg",
                                                         (v.width,v.height))[0]*255).astype(np.uint8))
                    for view,v in zip(VIEW_NAMES,views)]
            truth,truth_frames,check=None,None,None
            manual={"points":json.loads(Path(manual_path).read_text()),"side":int(side)}
        print(f"Running {name}",flush=True)
        compare(model,target,views,photos,truth,truth_frames,check,manual)
        print(f"Completed {name}",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--real",nargs=4,action="append",default=[],
                        metavar=("OBSERVATIONS","PHOTOS","MANUAL","SIDE"))
    parser.add_argument("--case",action="append")
    run(parser.parse_args())
