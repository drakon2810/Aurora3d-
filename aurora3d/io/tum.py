"""TUM RGB-D benchmark sequences -> frame layout.

https://cvg.cit.tum.de/data/datasets/rgbd-dataset
"""

from pathlib import Path

import numpy as np
from PIL import Image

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


def quat_to_matrix(qx, qy, qz, qw):
    q = np.array([qw, qx, qy, qz], float)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def convert_tum(seq_dir, out_dir, step=1, max_frames=None, max_dt=0.02):
    seq_dir, out = Path(seq_dir), Path(out_dir)
    rgb = _read_list(seq_dir / "rgb.txt")
    depth = _read_list(seq_dir / "depth.txt")
    gt = np.array([[float(v) for v in r] for r in _read_list(seq_dir / "groundtruth.txt")])

    rgb_t = np.array([float(r[0]) for r in rgb])
    depth_t = np.array([float(r[0]) for r in depth])
    di, ddt = _nearest(rgb_t, depth_t)
    gi, gdt = _nearest(rgb_t, gt[:, 0])
    ok = np.flatnonzero((ddt < max_dt) & (gdt < max_dt))[::step]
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
        _, tx, ty, tz, qx, qy, qz, qw = gt[gi[i]]
        pose = np.eye(4)
        pose[:3, :3] = quat_to_matrix(qx, qy, qz, qw)
        pose[:3, 3] = tx, ty, tz
        np.savetxt(out / "pose" / f"{fid}.txt", pose, fmt="%f")
    return len(ok)
