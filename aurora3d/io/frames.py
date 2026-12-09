from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from aurora3d.labels import SCANNET20

DEPTH_SHIFT = 1000.0


@dataclass
class Frame:
    frame_id: int
    color: np.ndarray
    depth: np.ndarray
    pose: np.ndarray
    seg: np.ndarray | None = None
    seg_conf: np.ndarray | None = None
    inst: np.ndarray | None = None


def read_matrix(path):
    return np.loadtxt(path, dtype=np.float64)


class FrameScene:
    """Scene stored in the ScanNet SensReader export layout (see README).
    depth: folder with the depth maps, e.g. depth_refined for refined iPhone depth."""

    def __init__(self, root, depth="depth"):
        self.root = Path(root)
        self.depth = depth
        if not (self.root / depth).is_dir():
            raise FileNotFoundError(f"{self.root} has no {depth}/ folder")
        self.frame_ids = sorted(int(p.stem) for p in (self.root / depth).glob("*.png"))
        K = read_matrix(self.root / "intrinsic" / "intrinsic_depth.txt")
        self.intrinsic = K[:3, :3].astype(np.float64)
        first = Image.open(self._path(depth, self.frame_ids[0], "png"))
        self.width, self.height = first.size

    @property
    def name(self):
        return self.root.name

    def _path(self, kind, fid, ext):
        return self.root / kind / f"{fid}.{ext}"

    @property
    def classes(self):
        """Class names of the label numbers in seg/ and inst/."""
        p = self.root / "seg" / "classes.txt"
        if p.exists():
            return [line.strip() for line in p.read_text().splitlines() if line.strip()]
        return list(SCANNET20)  # segmentation made by older versions

    def has_segmentation(self):
        seg_dir = self.root / "seg"
        return seg_dir.is_dir() and any(seg_dir.glob("*.png"))

    def has_instances(self):
        inst_dir = self.root / "inst"
        return inst_dir.is_dir() and any(inst_dir.glob("*.png"))

    def color_path(self, fid):
        for ext in ("jpg", "png"):
            p = self._path("color", fid, ext)
            if p.exists():
                return p
        raise FileNotFoundError(f"no color image for frame {fid}")

    def _resize(self, img, nearest):
        if img.size != (self.width, self.height):
            img = img.resize((self.width, self.height), Image.NEAREST if nearest else Image.BILINEAR)
        return np.asarray(img)

    def load(self, fid, with_seg=True):
        depth = np.asarray(Image.open(self._path(self.depth, fid, "png"))).astype(np.float32) / DEPTH_SHIFT
        color = self._resize(Image.open(self.color_path(fid)).convert("RGB"), nearest=False)
        pose = read_matrix(self._path("pose", fid, "txt"))
        frame = Frame(fid, color, depth, pose)
        seg_path = self._path("seg", fid, "png")
        if with_seg and seg_path.exists():
            frame.seg = self._resize(Image.open(seg_path), nearest=True)
            conf_path = self._path("seg_conf", fid, "png")
            if conf_path.exists():
                frame.seg_conf = self._resize(Image.open(conf_path), nearest=True).astype(np.float32) / 255.0
            inst_path = self._path("inst", fid, "png")
            if inst_path.exists():
                frame.inst = self._resize(Image.open(inst_path), nearest=True)
        return frame

    def iter_frames(self, step=1, with_seg=True):
        for fid in self.frame_ids[::step]:
            frame = self.load(fid, with_seg=with_seg)
            # ScanNet stores -inf poses for frames with lost tracking
            if np.all(np.isfinite(frame.pose)):
                yield frame

    def poses(self, step=1):
        out = [read_matrix(self._path("pose", fid, "txt")) for fid in self.frame_ids[::step]]
        return np.array([p for p in out if np.all(np.isfinite(p))])

    def up_direction(self):
        # people hold the camera roughly upright, so the average camera "up" (-y) is the world up
        up = -self.poses(step=max(1, len(self.frame_ids) // 200))[:, :3, 1].mean(0)
        return up / np.linalg.norm(up)

    def load_gt(self):
        p = self.root / "gt" / "gt_points.npz"
        if not p.exists():
            return None
        d = np.load(p)
        return d["points"], d["semantic"], d["instance"]
