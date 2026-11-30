import json
import struct
import zlib
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData

from aurora3d.labels import nyu40_to_scannet20_lut


def _read(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))


def export_sens(sens_path, out_dir, frame_skip=1, max_frames=None):
    """Unpack a ScanNet .sens file into color/ depth/ pose/ intrinsic/ folders."""
    out_dir = Path(out_dir)
    for d in ("color", "depth", "pose", "intrinsic"):
        (out_dir / d).mkdir(parents=True, exist_ok=True)

    with open(sens_path, "rb") as f:
        version, = _read(f, "<I")
        if version != 4:
            raise ValueError(f"unsupported .sens version {version}")
        strlen, = _read(f, "<Q")
        f.read(strlen)
        intr_color = np.array(_read(f, "<16f")).reshape(4, 4)
        _read(f, "<16f")
        intr_depth = np.array(_read(f, "<16f")).reshape(4, 4)
        _read(f, "<16f")
        color_comp, depth_comp = _read(f, "<ii")
        _, _, depth_w, depth_h = _read(f, "<IIII")
        depth_shift, = _read(f, "<f")
        num_frames, = _read(f, "<Q")
        if color_comp != 2 or depth_comp != 1:
            raise ValueError("expected jpeg color and zlib depth")

        np.savetxt(out_dir / "intrinsic" / "intrinsic_color.txt", intr_color, fmt="%f")
        np.savetxt(out_dir / "intrinsic" / "intrinsic_depth.txt", intr_depth, fmt="%f")

        written = 0
        for i in range(num_frames):
            pose = np.array(_read(f, "<16f")).reshape(4, 4)
            _read(f, "<QQ")
            color_size, depth_size = _read(f, "<QQ")
            color_data = f.read(color_size)
            depth_data = f.read(depth_size)
            if i % frame_skip:
                continue
            Image.open(BytesIO(color_data)).save(out_dir / "color" / f"{i}.jpg", quality=95)
            depth = np.frombuffer(zlib.decompress(depth_data), dtype=np.uint16).reshape(depth_h, depth_w)
            if depth_shift != 1000:
                depth = (depth.astype(np.float32) * (1000.0 / depth_shift)).astype(np.uint16)
            Image.fromarray(depth).save(out_dir / "depth" / f"{i}.png")
            np.savetxt(out_dir / "pose" / f"{i}.txt", pose, fmt="%f")
            written += 1
            if max_frames and written >= max_frames:
                break
    return written


def load_scannet_gt(scan_dir, scene_id=None):
    """Per-vertex GT of the ScanNet mesh: (points, semantic ScanNet20, instance id, -1 = none)."""
    scan_dir = Path(scan_dir)
    scene_id = scene_id or scan_dir.name
    ply = PlyData.read(str(scan_dir / f"{scene_id}_vh_clean_2.labels.ply"))
    v = ply["vertex"]
    points = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    nyu = np.asarray(v["label"]).astype(np.int64).clip(0, 255)
    semantic = nyu40_to_scannet20_lut()[nyu]

    instance = np.full(len(points), -1, dtype=np.int32)
    segs_path = scan_dir / f"{scene_id}_vh_clean_2.0.010000.segs.json"
    agg_path = scan_dir / f"{scene_id}.aggregation.json"
    if segs_path.exists() and agg_path.exists():
        seg_indices = np.array(json.loads(segs_path.read_text())["segIndices"])
        for group in json.loads(agg_path.read_text())["segGroups"]:
            mask = np.isin(seg_indices, group["segments"])
            instance[mask] = group["objectId"]
    return points, semantic, instance


def write_gt(points, semantic, instance, scene_dir):
    out = Path(scene_dir) / "gt"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "gt_points.npz", points=points, semantic=semantic, instance=instance)
