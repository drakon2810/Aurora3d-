"""Replica scenes as rendered by NICE-SLAM -> frame layout.

Layout: <scene>/results/frame000000.jpg, depth000000.png, <scene>/traj.txt
https://github.com/cvg/nice-slam
"""

import re
from pathlib import Path

import numpy as np
from PIL import Image

ZIP_URL = "https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip"
SCENES = ["room0", "room1", "room2", "office0", "office1", "office2", "office3", "office4"]

WIDTH, HEIGHT = 1200, 680
FX, FY, CX, CY = 600.0, 600.0, 599.5, 339.5
DEPTH_SCALE = 6553.5

FRAME_RE = re.compile(r"(?:^|/)results/(frame|depth)(\d+)\.(jpg|png)$")


def wanted_member(name, scene, step=1, max_frames=None):
    """Whether a member of Replica.zip is needed for this scene and frame step."""
    if f"/{scene}/" not in "/" + name:
        return False
    if name.endswith(f"{scene}/traj.txt"):
        return True
    m = FRAME_RE.search(name)
    if not m:
        return False
    idx = int(m.group(2))
    if idx % step:
        return False
    return max_frames is None or idx // step < max_frames


def convert_replica(scene_dir, out_dir, step=1, max_frames=None):
    scene_dir, out = Path(scene_dir), Path(out_dir)
    poses = np.loadtxt(scene_dir / "traj.txt").reshape(-1, 4, 4)
    results = scene_dir / "results"

    for d in ("color", "depth", "pose", "intrinsic"):
        (out / d).mkdir(parents=True, exist_ok=True)
    K = np.eye(4)
    K[0, 0], K[1, 1], K[0, 2], K[1, 2] = FX, FY, CX, CY
    np.savetxt(out / "intrinsic" / "intrinsic_depth.txt", K, fmt="%f")
    np.savetxt(out / "intrinsic" / "intrinsic_color.txt", K, fmt="%f")

    n = 0
    for idx in range(0, len(poses), step):
        color = results / f"frame{idx:06d}.jpg"
        depth = results / f"depth{idx:06d}.png"
        if not (color.exists() and depth.exists()):
            continue
        Image.open(color).convert("RGB").save(out / "color" / f"{idx}.jpg", quality=95)
        d = np.asarray(Image.open(depth)).astype(np.float32)
        Image.fromarray(np.round(d * (1000.0 / DEPTH_SCALE)).astype(np.uint16)).save(out / "depth" / f"{idx}.png")
        np.savetxt(out / "pose" / f"{idx}.txt", poses[idx], fmt="%f")
        n += 1
        if max_frames and n >= max_frames:
            break
    if n == 0:
        raise RuntimeError(f"no frames found in {results}")
    return n
