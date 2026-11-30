"""TUM RGB-D benchmark sequences -> frame layout.

https://cvg.cit.tum.de/data/datasets/rgbd-dataset
"""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

BASE_URL = "https://cvg.cit.tum.de/rgbd/dataset"

# fr1/fr2 depth is pre-registered to the distorted color image, so TUM recommends
# the ROS default intrinsics there; fr3 images are already undistorted.
INTRINSICS = {
    "freiburg1": (525.0, 525.0, 319.5, 239.5),
    "freiburg2": (525.0, 525.0, 319.5, 239.5),
    "freiburg3": (535.4, 539.2, 320.1, 247.6),
}
DEPTH_SCALE = 5000.0


def sequence_name(name):
    """'fr1_room' or 'rgbd_dataset_freiburg1_room' -> 'rgbd_dataset_freiburg1_room'."""
    if name.startswith("rgbd_dataset_"):
        return name
    if name.startswith("fr") and name[2].isdigit() and name[3] == "_":
        return f"rgbd_dataset_freiburg{name[2]}_{name[4:]}"
    raise ValueError(f"unknown TUM sequence '{name}', use e.g. fr1_room or fr3_long_office_household")


def sequence_url(name):
    seq = sequence_name(name)
    group = seq.split("_")[2]
    return f"{BASE_URL}/{group}/{seq}.tgz"


def _read_list(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append(line.split())
    return rows


def _nearest(t, times):
    i = np.searchsorted(times, t)
    i = np.clip(i, 1, len(times) - 1)
    left = times[i - 1]
    right = times[i]
    i = np.where(np.abs(t - left) < np.abs(t - right), i - 1, i)
    return i, np.abs(times[i] - t)


def interpolate_poses(gt, times, max_gap=0.05):
    """Camera-to-world poses at the given times (linear position, slerp rotation)."""
    t, idx = np.unique(gt[:, 0], return_index=True)
    gt = gt[idx]
    i = np.clip(np.searchsorted(t, times), 1, len(t) - 1)
    ok = (times >= t[0]) & (times <= t[-1]) & (t[i] - t[i - 1] < max_gap)

    poses = np.tile(np.eye(4), (len(times), 1, 1))
    for k in range(3):
        poses[:, k, 3] = np.interp(times, t, gt[:, 1 + k])
    inside = np.clip(times, t[0], t[-1])
    poses[:, :3, :3] = Slerp(t, Rotation.from_quat(gt[:, 4:8]))(inside).as_matrix()
    return poses, ok


def convert_tum(seq_dir, out_dir, step=1, max_frames=None, max_dt=0.02, pose_time_offset=-0.02):
    """pose_time_offset: poses are taken at depth timestamp + offset. On fr1_room the
    depth frames line up best with mocap about 20 ms before their timestamp."""
    seq_dir, out = Path(seq_dir), Path(out_dir)
    rgb = _read_list(seq_dir / "rgb.txt")
    depth = _read_list(seq_dir / "depth.txt")
    gt = np.array([[float(v) for v in r] for r in _read_list(seq_dir / "groundtruth.txt")])

    rgb_t = np.array([float(r[0]) for r in rgb])
    depth_t = np.array([float(r[0]) for r in depth])
    di, ddt = _nearest(rgb_t, depth_t)
    poses, pose_ok = interpolate_poses(gt, depth_t[di] + pose_time_offset)
    ok = np.flatnonzero((ddt < max_dt) & pose_ok)[::step]
    if max_frames:
        ok = ok[:max_frames]
    if len(ok) == 0:
        raise RuntimeError(f"no rgb/depth/pose matches in {seq_dir}")

    for d in ("color", "depth", "pose", "intrinsic"):
        (out / d).mkdir(parents=True, exist_ok=True)

    group = next((g for g in INTRINSICS if g in seq_dir.name), "freiburg1")
    fx, fy, cx, cy = INTRINSICS[group]
    K = np.eye(4)
    K[0, 0], K[1, 1], K[0, 2], K[1, 2] = fx, fy, cx, cy
    np.savetxt(out / "intrinsic" / "intrinsic_depth.txt", K, fmt="%f")
    np.savetxt(out / "intrinsic" / "intrinsic_color.txt", K, fmt="%f")

    for fid, i in enumerate(ok):
        Image.open(seq_dir / rgb[i][1]).convert("RGB").save(out / "color" / f"{fid}.jpg", quality=95)
        d = np.asarray(Image.open(seq_dir / depth[di[i]][1])).astype(np.float32)
        d_mm = np.round(d * (1000.0 / DEPTH_SCALE)).astype(np.uint16)
        Image.fromarray(d_mm).save(out / "depth" / f"{fid}.png")
        np.savetxt(out / "pose" / f"{fid}.txt", poses[i], fmt="%f")
    return len(ok)
