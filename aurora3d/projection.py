from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

from aurora3d.labels import IGNORE


@dataclass
class VoteConfig:
    frame_step: int = 5
    min_depth: float = 0.1
    max_depth: float = 4.0
    depth_tol: float = 0.03
    depth_tol_rel: float = 0.02
    weighting: str = "uniform"  # uniform | weighted
    # exponents of the weight terms, 0 switches a term off
    w_confidence: float = 1.0
    w_angle: float = 1.0
    w_distance: float = 1.0
    w_sharpness: float = 1.0
    distance_scale: float = 2.0


def frame_sharpness(color):
    gray = Image.fromarray(color).convert("L")
    lap = np.asarray(gray.filter(ImageFilter.FIND_EDGES), dtype=np.float32)
    return float(lap.var())


def observation_weights(cfg, conf, cos_angle, z, sharpness):
    if cfg.weighting == "uniform":
        return np.ones_like(z, dtype=np.float32)
    if cfg.weighting != "weighted":
        raise ValueError(f"unknown weighting '{cfg.weighting}'")
    w = np.ones_like(z, dtype=np.float32)
    if cfg.w_confidence and conf is not None:
        w *= conf ** cfg.w_confidence
    if cfg.w_angle:
        w *= np.clip(cos_angle, 0.05, 1.0) ** cfg.w_angle
    if cfg.w_distance:
        w *= (1.0 / (1.0 + (z / cfg.distance_scale) ** 2)) ** cfg.w_distance
    if cfg.w_sharpness:
        w *= sharpness ** cfg.w_sharpness
    return w


def visible_vertices(vertices, frame, K, cfg):
    """Indices of vertices seen in the frame and their pixel coordinates / depth."""
    world_to_cam = np.linalg.inv(frame.pose)
    pc = vertices @ world_to_cam[:3, :3].T + world_to_cam[:3, 3]
    z = pc[:, 2]
    idx = np.flatnonzero((z > cfg.min_depth) & (z < cfg.max_depth))
    pc, z = pc[idx], z[idx]

    h, w = frame.depth.shape
    u = np.rint(K[0, 0] * pc[:, 0] / z + K[0, 2]).astype(np.int64)
    v = np.rint(K[1, 1] * pc[:, 1] / z + K[1, 2]).astype(np.int64)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    idx, u, v, z = idx[inside], u[inside], v[inside], z[inside]

    d = frame.depth[v, u]
    tol = cfg.depth_tol + cfg.depth_tol_rel * z
    ok = (d > 0) & (np.abs(z - d) < tol)
    return idx[ok], u[ok], v[ok], z[ok]


def project_labels(scene, vertices, normals, cfg, progress=None):
    """Accumulate per-vertex class votes from all segmented frames.

    Returns (labels, votes, classes, n_obs): labels is the argmax class per
    vertex (IGNORE if the vertex never got a valid vote), votes the (N, C)
    weighted votes for the C classes that appear in the frames (their numbers
    in `classes`) and n_obs how many frames saw each vertex.
    """
    if not scene.has_segmentation():
        raise RuntimeError(f"{scene.root} has no seg/ folder, run segmentation first")

    vertices = np.asarray(vertices, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    n = len(vertices)
    # one column per class seen so far, with 150 classes a full matrix would not fit in memory
    column = np.full(256, -1)
    classes = []
    votes = np.zeros((n, 16), dtype=np.float32)
    n_obs = np.zeros(n, dtype=np.int32)

    frames = list(scene.frame_ids[::cfg.frame_step])
    sharp = {}
    if cfg.weighting == "weighted" and cfg.w_sharpness:
        for fid in frames:
            sharp[fid] = frame_sharpness(scene.load(fid, with_seg=False).color)
        ref = np.percentile(list(sharp.values()), 90)
        sharp = {k: min(1.0, s / ref) for k, s in sharp.items()}

    it = scene.iter_frames(step=cfg.frame_step)
    if progress:
        it = progress(it, total=len(frames))
    for frame in it:
        if frame.seg is None:
            continue
        idx, u, v, z = visible_vertices(vertices, frame, scene.intrinsic, cfg)
        if len(idx) == 0:
            continue
        n_obs[idx] += 1
        lab = frame.seg[v, u]
        keep = lab != IGNORE
        idx, u, v, z, lab = idx[keep], u[keep], v[keep], z[keep], lab[keep]

        ray = frame.pose[:3, 3] - vertices[idx]
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        cos_angle = np.abs(np.sum(normals[idx] * ray, axis=1))
        conf = frame.seg_conf[v, u] if frame.seg_conf is not None else None

        w = observation_weights(cfg, conf, cos_angle, z, sharp.get(frame.frame_id, 1.0))
        for c in np.unique(lab[column[lab] < 0]):
            column[c] = len(classes)
            classes.append(int(c))
        while len(classes) > votes.shape[1]:
            votes = np.hstack([votes, np.zeros((n, votes.shape[1]), np.float32)])
        np.add.at(votes.reshape(-1), idx * votes.shape[1] + column[lab], w)

    order = np.argsort(classes)
    classes = np.array(classes, dtype=np.uint8)[order]
    votes = votes[:, :len(classes)][:, order]
    labels = np.full(n, IGNORE, dtype=np.uint8)
    seen = votes.sum(axis=1) > 0
    labels[seen] = classes[votes[seen].argmax(axis=1)]
    return labels, votes, classes, n_obs
