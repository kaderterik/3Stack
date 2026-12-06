"""Align VGGT to FLAME on non-nasal landmarks and test one guarded depth proposal."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from backend.flame import FlameModel, nose_visibility
from experiments.e0_validation.validate import relative_geometry, neutral_camera
from experiments.nose_45.analysis import anchor, regional_vertices
from experiments.nose_45.render import board, project_camera, raster, vertex_normals
from experiments.nose_d.camera import estimate_cameras
from experiments.nose_d.refinement import refine_nose
from experiments.nose_silhouette.refine import nasal_window

ANCHORS = (33, 133, 263, 362, 159, 145, 386, 374, 70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
           50, 280, 205, 425, 61, 291, 152, 17, 0)


def rms(rows):
    return float(np.sqrt(np.mean(np.square(rows))))


def sample(field, pixel, box):
    xy = (pixel-box[:2]) * (field.shape[0]/(box[2]-box[0]))
    x,y = np.rint(xy - .5).astype(int).T
    if not ((x>=0)&(x<field.shape[1])&(y>=0)&(y<field.shape[0])).all():
        raise ValueError("Projected nasal/face sample outside VGGT crop")
    return field[y,x]


def similarity(source, target, weights):
    """Positive-scale proper rotation with robust reweighting in model units."""
    weights = weights.copy()
    initial = weights.copy()
    for _ in range(5):
        weights /= weights.sum()
        mean_x,mean_y = (weights @ data for data in (source,target))
        a,b = source-mean_x,target-mean_y
        u,d,v = np.linalg.svd(a.T @ (weights[:,None]*b))
        handed = np.sign(np.linalg.det(u@v))
        rot = u @ np.diag([1,1,handed]) @ v
        scale = (d @ [1,1,handed]) / np.sum(weights*np.square(a).sum(1))
        shift = mean_y - scale*mean_x@rot
        residual = np.linalg.norm(scale*source@rot+shift-target,axis=1)
        weights = initial*np.minimum(1,.005/np.maximum(residual,1e-8))
    return float(scale),rot,shift


def align(model, views, model_points, pred):
    local = np.flatnonzero(np.isin(model.ids,ANCHORS))
    target = anchor(model_points,model)[local]
    source, confidence = [], []
    for view, points, conf, box in zip(views,pred["depth_points"],pred["depth_confidence"],pred["boxes"]):
        image_points = np.asarray(view.landmarks)[model.ids[local]]*[view.width,view.height]
        source.append(sample(points,image_points,box))
        confidence.append(sample(conf,image_points,box))
    known = np.stack([target]*len(views))
    source,confidence = np.asarray(source),np.asarray(confidence)
    # Hold out an anatomical subset in all three views so a second projection of the
    # same point cannot make a validation sample also appear in fitting.
    holdout = np.arange(len(local)) % 4 == 1
    trusted = np.isfinite(source).all(axis=-1) & (confidence >= np.quantile(confidence,.20,axis=1)[:,None])
    keep = trusted & ~holdout[None]
    weights = np.where(keep,confidence,0.)
    weights /= np.maximum(weights.sum(axis=1,keepdims=True),1e-9)
    scale,rotation,shift = similarity(source[keep],known[keep],weights[keep])
    fit_xyz = scale*source@rotation+shift
    err = np.linalg.norm(fit_xyz-known,axis=-1)
    validation = [rms(err[i,holdout&trusted[i]]) for i in range(len(views))]
    ex = pred["world_to_camera"][:,:,:3]
    rel = ex @ ex[0].T
    yaw = -np.degrees(np.arctan2(rel[:,0,2],rel[:,2,2]))
    info = {"scale":scale,"rotation":rotation.tolist(),"translation":shift.tolist(),"rotation_det":float(np.linalg.det(rotation)),
            "training_count":int(keep.sum()),"training_rms":rms(err[keep]),"heldout_anchor_rms_by_view":validation,
            "heldout_anchor_rms":rms(err[trusted&holdout[None]]),"nose_excluded":True,
            "vggt_yaw_relative_to_front_deg":yaw.tolist(),
            "vggt_focal_px":pred["intrinsics"][:,0,0].tolist()}
    return (scale,rotation,shift),info


def extract_constraints(model, points, frames, pred, transform):
    scale,rotation,shift = transform
    vertices, labels = regional_vertices(model)
    normals = vertex_normals(points,model.triangles)[vertices]
    values = np.full((3,len(vertices)), np.nan)
    details = []
    for index,(camera,view_rot,focal,size,_) in enumerate(frames):
        pixel = project_camera(camera,focal,size)
        z,hit = camera[:,2],pixel[vertices]
        face = (normals @ view_rot)[:,2]
        box = pred["boxes"][index]
        in_crop = ((hit>=box[:2]+1)&(hit<box[2:]-1)).all(axis=1)
        visible = nose_visibility(pixel,z,model.triangles,hit,z[vertices])
        usable = in_crop & visible & (face>.35)
        ids = np.flatnonzero(usable)
        depth_world = sample(pred["depth_points"][index],hit[ids],box)*scale@rotation+shift
        map_world = sample(pred["point_map"][index],hit[ids],box)*scale@rotation+shift
        confidence = sample(pred["depth_confidence"][index],hit[ids],box)
        point_confidence = sample(pred["point_confidence"][index],hit[ids],box)
        consistent = np.linalg.norm(depth_world-map_world,axis=1)<.007
        offset = depth_world-points[vertices[ids]]
        normal_error = np.einsum("ij,ij->i",offset,normals[ids])
        tangent = np.linalg.norm(offset-normal_error[:,None]*normals[ids],axis=1)
        keep = (consistent & (confidence>=np.quantile(confidence,.30)) &
                (point_confidence>=np.quantile(point_confidence,.25)) &
                (tangent<.010) & (np.abs(normal_error)<.010)) if len(ids) else np.zeros(0,dtype=bool)
        values[index,ids[keep]]=normal_error[keep]
        details.append({"visible":len(ids),"confidence_filtered":int(keep.sum())})
    matches = []
    for index,row in enumerate(values.T):
        good = row[np.isfinite(row)]
        if len(good)<2 or np.ptp(good)>.004:
            continue
        matches.append(SimpleNamespace(vertex=int(vertices[index]),region=str(labels[index]),
                                       normal_offset=float(np.median(good)),confidence=float(len(good)/3)))
    return matches,details


def figures(root, model, baseline, result, reference, pred, metadata):
    angles=(0,45,-45)
    rows=[]
    selected=[]
    last_label = "VGGT destekli" if metadata["changed"] else "Kapı sonrası B"
    for name,points in (("3B referans", reference),("B",baseline),(last_label,result)):
        images=[]
        for yaw in angles:
            camera,_,focal,size,_=neutral_camera(points,yaw)
            image,_,_=raster(camera,project_camera(camera,focal,size),model.triangles,size)
            base_cam,_,_,_,_=neutral_camera(baseline,yaw)
            center = project_camera(anchor(base_cam,model),focal,size)[model.ids==4][0].astype(int)
            x,y=center
            images.append(image.crop((x-90,y-105,x+90,y+70)))
        rows.append((name,images))
    note = "Aynı kamera ve ışık. " + ("Derinlik adayı uygulandı." if metadata["changed"] else "Güven kapısı B geometrisini korudu.")
    headers=("Ön 0°","Sağ +45°","Sol −45°")
    board(root/"burun-karsilastirma.jpg","Kemerli 3B test · VGGT ve FLAME",note,headers,rows,(220,180))
    for name, field in (("Girdi",pred["rgb"]),("Derinlik",pred["depth"][...,0]),
                        ("Depth güveni",pred["depth_confidence"]),("Point güveni",pred["point_confidence"])):
        if field.ndim==3:
            lo,hi=np.percentile(field,[4,96],axis=(1,2))
            field=(255*np.clip((field-lo[:,None,None])/(hi-lo+1e-8)[:,None,None],0,1)).astype(np.uint8)
        selected.append((name,[Image.fromarray(i).convert("RGB") for i in field]))
    board(root/"vggt-haritalar.jpg","VGGT-1B · Aynı üç kare","Derinlik ve güven haritaları panel başına renklendirildi.",
          headers,selected,(200,180))


def run(args):
    torch.set_num_threads(2)
    model=FlameModel.load(args.model)
    baseline=json.loads((args.case/"B.json").read_text())
    views=[SimpleNamespace(**v) for v in json.loads((args.case/"observations.json").read_text())["views"]]
    with np.load(args.case/"reference.npz",allow_pickle=False) as file:
        reference=file["neutral"]
    with np.load(args.output/"predictions.npz",allow_pickle=False) as file:
        pred=dict(file)
    positions=np.asarray(baseline["positions"])
    frames,_=estimate_cameras(model,views,baseline)
    transform, alignment=align(model,views,positions,pred)
    matches,coverage=extract_constraints(model,positions,frames,pred,transform)
    safe_alignment = alignment["heldout_anchor_rms"] <= .006 and max(alignment["heldout_anchor_rms_by_view"]) <= .009
    enough_matches = len(matches)>=12 and len({match.region for match in matches})>=2
    candidate,info=(refine_nose(model,views,baseline,frames,[],matches) if safe_alignment and enough_matches
                    else (baseline,{"adopted":False,"reason":"held-out alignment or two-view nasal support below threshold"}))
    output=np.asarray(candidate["positions"])
    original_score = relative_geometry(model,positions,reference)
    candidate_score = relative_geometry(model,output,reference)
    meaningful = (candidate_score["dorsum_shape_rms_after_chord"] < .95*original_score["dorsum_shape_rms_after_chord"]
                  and candidate_score["hump_height_absolute_error"] < original_score["hump_height_absolute_error"]
                  and candidate_score["nasal_vertex_rms"] <= 1.02*original_score["nasal_vertex_rms"]
                  and all(candidate_score["regional_anchor_3d_rms"][key]
                          <= original_score["regional_anchor_3d_rms"][key]+.0002 for key in ("tip","base")))
    result={"alignment":alignment,"regional_constraints":{r:sum(match.region==r for match in matches)
             for r in sorted({match.region for match in matches})},"view_coverage":coverage,
            "multi_view_constraints":len(matches),"alignment_accepted":safe_alignment,
            "changed":bool(np.any(positions!=output)),"proposal":info,"meaningful_arch_improvement":bool(meaningful),
            "scores":{"B":original_score,"VGGT":candidate_score},
            "same_topology":np.array_equal(candidate["triangles"],baseline["triangles"]),
            "same_outside_nose":np.array_equal(positions[nasal_window(model.template.numpy())==0],
                                               output[nasal_window(model.template.numpy())==0])}
    (args.output/"comparison.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    figures(args.output,model,positions,output,reference,pred,result)
    print(json.dumps({k:v for k,v in result.items() if k!="scores"},indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--case",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args())
