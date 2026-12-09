"""iPhone LiDAR recordings from the Stray Scanner app -> frame layout.

Layout: rgb.mp4, depth/000000.png (uint16 mm, 256x192), confidence/000000.png (0, 1, 2),
odometry.csv (ARKit pose and intrinsics per frame), camera_matrix.csv.
"""

import csv
import zipfile
from pathlib import Path

import av
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial.transform import Rotation


def find_recording(path):
    """Folder with odometry.csv inside path (a folder or an already extracted zip)."""
    path = Path(path)
    if (path / "odometry.csv").exists():
        return path
    found = sorted(path.rglob("odometry.csv"))
    if not found:
        raise FileNotFoundError(f"no odometry.csv in {path}, is it a Stray Scanner recording?")
    return found[0].parent


def extract_zip(archive, target):
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if not n.startswith("__MACOSX/")]
        z.extractall(target, names)
    return find_recording(target)


def read_odometry(path):
    """Camera-to-world poses. Stray Scanner already stores them for a camera looking
    along +z with y down (depth of nearby frames lines up only this way), the world
    y axis points against gravity."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    head = [h.strip() for h in rows[0]]
    col = {h: i for i, h in enumerate(head)}
    frames, poses, intrinsics = [], [], []
    for r in rows[1:]:
        if not r:
            continue
        v = lambda k: float(r[col[k]])
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([v("qx"), v("qy"), v("qz"), v("qw")]).as_matrix()
        T[:3, 3] = v("x"), v("y"), v("z")
        frames.append(int(r[col["frame"]]))
        poses.append(T)
        intrinsics.append([v(k) for k in ("fx", "fy", "cx", "cy")] if "fx" in col else None)
    return np.array(frames), np.array(poses), intrinsics


def quarter_turns(poses):
    """How many times the images have to turn clockwise so that the world up points up.
    The video is always stored in landscape, so a phone held upright gives sideways
    images, and Mask2Former works much worse on those."""
    up = (poses[:, :3, :3].transpose(0, 2, 1) @ np.array([0.0, 1.0, 0.0]))[:, :2].mean(0)
    # direction of world up in the image, (x right, y down)
    angle = np.degrees(np.arctan2(up[0], -up[1]))
    return int(np.round(-angle / 90.0)) % 4


def turn_clockwise(K, pose, width, height):
    """Camera of the same image turned 90 degrees clockwise: u' = h - 1 - v, v' = u."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    K2 = np.eye(3)
    K2[0, 0], K2[1, 1], K2[0, 2], K2[1, 2] = fy, fx, height - 1 - cy, cx
    R = np.eye(4)
    R[:3, :3] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]  # inverse of the camera turn x' = -y, y' = x
    return K2, pose @ R, height, width


def scale_intrinsics(K, s):
    K = K.copy()
    K[0, 0] *= s
    K[1, 1] *= s
    K[0, 2] = (K[0, 2] + 0.5) * s - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * s - 0.5
    return K


def drop_edges(depth, jump=0.05):
    """Removes depth pixels next to a jump of more than `jump` times the depth. The phone
    smooths its depth over object edges, so these pixels float in the air between the
    object and the wall behind it and turn into ragged fringes on the mesh."""
    d = depth.astype(np.float32)
    valid = d > 0
    hi = ndimage.maximum_filter(np.where(valid, d, 0), size=3)
    lo = ndimage.minimum_filter(np.where(valid, d, np.inf), size=3)
    out = depth.copy()
    out[valid & (hi - lo > jump * d)] = 0
    return out


def upsample_depth(depth, width, height):
    """Bilinear where all neighbours have depth, empty elsewhere (no blending across holes)."""
    d = Image.fromarray(depth.astype(np.float32)).resize((width, height), Image.BILINEAR)
    v = Image.fromarray((depth > 0).astype(np.float32)).resize((width, height), Image.BILINEAR)
    d, v = np.asarray(d), np.asarray(v)
    return np.where(v > 0.999, np.round(d), 0).astype(np.uint16)


def video_size(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return stream.width, stream.height


def video_frames(path, wanted, width, height):
    """Yields (frame number, image). The number comes from the timestamp: the first
    frame can sit before 0 s and decoders drop it (MP4 edit list), so counting the
    decoded frames would put every colour image one frame off its pose."""
    with av.open(str(path)) as container:
        pts = np.sort([p.pts for p in container.demux(container.streams.video[0]) if p.pts is not None])
    wanted = set(int(i) for i in wanted)
    last = max(wanted)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            i = int(np.searchsorted(pts, frame.pts))
            if i in wanted:
                yield i, frame.reformat(width=width, height=height, format="rgb24").to_ndarray()
            if i >= last:
                break


def convert_stray(rec_dir, out_dir, step=5, max_frames=None, width=960, color_width=None,
                  min_confidence=1, edge_jump=0.05):
    """width: depth is stored at this width (before turning upright), the 256x192 LiDAR
    depth is scaled up so the labels keep the detail of the colour image. Colour keeps
    the full video size (or color_width), the texture is taken from it. The original
    LiDAR depth goes to lidar/ as well, it is the prompt for refine_depth."""
    rec, out = find_recording(rec_dir), Path(out_dir)
    frames, poses, intrinsics = read_odometry(rec / "odometry.csv")
    keep = np.arange(0, len(frames), step)
    keep = [i for i in keep if (rec / "depth" / f"{frames[i]:06d}.png").exists()]
    if max_frames:
        keep = keep[:max_frames]
    if not keep:
        raise RuntimeError(f"no frames with depth in {rec}")

    video_w, video_h = video_size(rec / "rgb.mp4")
    height = round(width * video_h / video_w)
    color_width = color_width or video_w
    color_height = round(color_width * video_h / video_w)
    # the focal length moves a little with autofocus, one camera for all frames is enough here
    if intrinsics[0] is not None:
        fx, fy, cx, cy = np.median([intrinsics[i] for i in keep], axis=0)
        K_video = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    else:
        K_video = np.loadtxt(rec / "camera_matrix.csv", delimiter=",")
    K, turn, w, h = scale_intrinsics(K_video, width / video_w), np.eye(4), width, height
    turns = quarter_turns(poses[keep])
    for _ in range(turns):
        K, turn, w, h = turn_clockwise(K, turn, w, h)

    for d in ("color", "depth", "lidar", "pose", "intrinsic"):
        (out / d).mkdir(parents=True, exist_ok=True)
    K4 = np.eye(4)
    K4[:3, :3] = K
    np.savetxt(out / "intrinsic" / "intrinsic_depth.txt", K4, fmt="%f")
    np.savetxt(out / "intrinsic" / "intrinsic_color.txt", K4, fmt="%f")

    n = 0
    for i, rgb in video_frames(rec / "rgb.mp4", keep, color_width, color_height):
        fid = frames[i]
        lidar = np.asarray(Image.open(rec / "depth" / f"{fid:06d}.png"))
        depth = lidar.copy()
        conf_path = rec / "confidence" / f"{fid:06d}.png"
        if conf_path.exists():
            depth[np.asarray(Image.open(conf_path)) < min_confidence] = 0
        if edge_jump:
            depth = drop_edges(depth, edge_jump)
        depth = upsample_depth(depth, width, height)
        rgb, depth, lidar = (np.rot90(a, -turns) for a in (rgb, depth, lidar))

        Image.fromarray(np.ascontiguousarray(rgb)).save(out / "color" / f"{fid}.jpg", quality=95)
        Image.fromarray(np.ascontiguousarray(depth)).save(out / "depth" / f"{fid}.png")
        Image.fromarray(np.ascontiguousarray(lidar)).save(out / "lidar" / f"{fid}.png")
        np.savetxt(out / "pose" / f"{fid}.txt", poses[i] @ turn, fmt="%f")
        n += 1
    return n
