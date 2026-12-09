import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import yaml
from tqdm import tqdm

from aurora3d import evaluation, tsdf
from aurora3d.export import export_for_viewer
from aurora3d.instances import cluster_instances, instance_summary
from aurora3d.labels import scannet20_lut
from aurora3d.io.frames import FrameScene
from aurora3d.projection import VoteConfig, project_labels
from aurora3d.texture import bake_texture, write_glb


def load_config(path=None, **overrides):
    path = Path(path) if path else Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    cfg = yaml.safe_load(path.read_text())
    for key, value in overrides.items():
        if value is None:
            continue
        section, name = key.split(".")
        cfg[section][name] = value
    return cfg


def build_mesh(scene, cfg, out_dir):
    rc = cfg["reconstruction"]
    cached = out_dir / "mesh_tsdf.ply"
    params = out_dir / "mesh_tsdf.json"
    if rc["mesh"] != "tsdf":
        return o3d.io.read_triangle_mesh(str(rc["mesh"]))
    if cached.exists() and params.exists() and json.loads(params.read_text()) == rc:
        print(f"using cached mesh {cached}")
        return o3d.io.read_triangle_mesh(str(cached))
    mesh, n = tsdf.integrate(scene, rc["voxel_size"], rc["sdf_trunc"], rc["depth_trunc"], rc["frame_step"])
    mesh = tsdf.clean(mesh, rc["min_triangles"])
    print(f"tsdf: {n} frames -> {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")
    o3d.io.write_triangle_mesh(str(cached), mesh)
    params.write_text(json.dumps(rc))
    return mesh


def estimate_up(scene, normals, semantic, min_floor=2000):
    """Floor normal if there is enough floor, otherwise the average camera up."""
    cam_up = scene.up_direction()
    if "floor" not in scene.classes:
        return cam_up
    floor = normals[semantic == scene.classes.index("floor")]
    if len(floor) < min_floor:
        return cam_up
    floor = floor * np.sign(floor @ cam_up)[:, None]
    up = floor.mean(0)
    up /= np.linalg.norm(up)
    if up @ cam_up < np.cos(np.radians(45)):
        return cam_up
    return up


def evaluate(scene, vertices, semantic, instance, cfg):
    gt = scene.load_gt()
    if gt is None:
        return None
    gt_sem, gt_inst = evaluation.transfer_gt(vertices, *gt, max_dist=cfg["evaluation"]["max_dist"])
    # GT has the 20 ScanNet classes, our classes are mapped onto them
    pred = scannet20_lut(scene.classes)[semantic]
    return {
        "semantic": evaluation.semantic_metrics(pred, gt_sem),
        "instance": evaluation.instance_metrics(instance, gt_inst, gt_sem),
    }


def run(scene_dir, out_dir, cfg):
    t0 = time.time()
    scene = FrameScene(scene_dir, cfg["reconstruction"].get("depth", "depth"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"scene {scene.name}: {len(scene.frame_ids)} frames, {scene.width}x{scene.height}, depth from {scene.depth}/")

    mesh = build_mesh(scene, cfg, out_dir)
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    vertices = np.asarray(mesh.vertices)
    normals = np.asarray(mesh.vertex_normals)
    colors = (np.asarray(mesh.vertex_colors) * 255).astype(np.uint8) if mesh.has_vertex_colors() \
        else np.full((len(vertices), 3), 180, np.uint8)
    triangles = np.asarray(mesh.triangles)

    vote_cfg = VoteConfig(**cfg["projection"])
    semantic, votes, vote_classes, n_obs = project_labels(scene, vertices, normals, vote_cfg, progress=tqdm)
    print(f"projection ({vote_cfg.weighting}): {np.mean(n_obs > 0):.1%} of vertices observed")

    instance, n_mask_frames = cluster_instances(vertices, semantic, **cfg["instances"], classes=scene.classes,
                                                scene=scene, cfg=vote_cfg, progress=tqdm)
    instances = instance_summary(vertices, semantic, instance, scene.classes)
    how = f"2D instance masks from {n_mask_frames} frames" if n_mask_frames else "geometry only"
    print(f"instances: {len(instances)} ({how})")

    metrics = evaluate(scene, vertices, semantic, instance, cfg)
    if metrics:
        print_metrics(metrics)

    texture = None
    if cfg["texture"]["enabled"]:
        t1 = time.time()
        size = cfg["texture"]["size"]
        tex_cfg = dataclasses.replace(vote_cfg, frame_step=cfg["texture"]["frame_step"])
        tex, uv, tri = bake_texture(scene, mesh, tex_cfg, size, progress=tqdm)
        write_glb(out_dir / "textured.glb", vertices, tri, uv, tex)
        texture = "textured.glb"
        print(f"texture: {size}x{size} atlas in {time.time() - t1:.0f}s")

    np.savez_compressed(out_dir / "labels.npz", semantic=semantic, instance=instance, votes=votes,
                        vote_classes=vote_classes, n_obs=n_obs)
    export_for_viewer(out_dir, vertices, colors, triangles, semantic, instance, instances, metrics,
                      scene.name, estimate_up(scene, normals, semantic), texture, scene.classes)
    (out_dir / "metrics.json").write_text(json.dumps({"config": cfg, "metrics": metrics}, indent=1))
    print(f"done in {time.time() - t0:.0f}s -> {out_dir}")
    return metrics


def print_metrics(m):
    s = m["semantic"]
    print(f"mIoU {s['mIoU']:.3f}  acc {s['accuracy']:.3f}  coverage {s['coverage']:.3f}")
    for name, iou in s["iou"].items():
        print(f"  {name:<16} {iou:.3f}")
    if m["instance"]:
        i = m["instance"]
        print(f"instances: P@50 {i['precision@50']:.3f}  R@50 {i['recall@50']:.3f}  "
              f"mean IoU {i['mean_best_iou']:.3f}  ({i['pred_instances']} pred / {i['gt_instances']} gt)")
