import json
import struct
import zlib
from io import BytesIO

import numpy as np
from PIL import Image

from aurora3d.io.frames import Frame, FrameScene
from aurora3d.io.scannet import export_sens
from aurora3d.labels import IGNORE, SCANNET20, ade20k_to_scannet20_lut
from aurora3d.projection import VoteConfig, visible_vertices
from aurora3d.segmentation import ade_probs_to_scannet

K = np.array([[100.0, 0, 31.5], [0, 100.0, 23.5], [0, 0, 1]])


def test_ade_lut():
    id2label = {0: "wall", 1: "sky", 2: "bed ", 3: "chest of drawers", 4: "swivel chair"}
    lut = ade20k_to_scannet20_lut(id2label)
    assert lut[0] == SCANNET20.index("wall")
    assert lut[1] == IGNORE
    assert lut[2] == SCANNET20.index("bed")
    assert lut[3] == SCANNET20.index("cabinet")
    assert lut[4] == SCANNET20.index("chair")


def test_probs_merge():
    lut = ade20k_to_scannet20_lut({0: "chair", 1: "armchair", 2: "sofa", 3: "sky"})
    probs = np.zeros((4, 1, 3), np.float32)
    probs[:, 0, 0] = [0.3, 0.3, 0.4, 0.0]   # chair classes together beat sofa
    probs[:, 0, 1] = [0.0, 0.0, 0.1, 0.9]   # mostly non-ScanNet -> ignore
    probs[:, 0, 2] = [0.0, 0.0, 1.0, 0.0]
    label, conf = ade_probs_to_scannet(probs, lut)
    assert label[0, 0] == SCANNET20.index("chair") and np.isclose(conf[0, 0], 0.6)
    assert label[0, 1] == IGNORE
    assert label[0, 2] == SCANNET20.index("sofa")


def test_occlusion():
    depth = np.full((48, 64), 2.0, np.float32)
    frame = Frame(0, np.zeros((48, 64, 3), np.uint8), depth, np.eye(4))
    verts = np.array([[0, 0, 2.0], [0, 0, 3.0], [0, 0, 1.0], [10, 0, 2.0]])
    idx, u, v, z = visible_vertices(verts, frame, K, VoteConfig())
    assert idx.tolist() == [0]
    assert (u[0], v[0]) == (32, 24)


def _write_sens(path, frames, w=8, h=6):
    with open(path, "wb") as f:
        f.write(struct.pack("<I", 4))
        name = b"test"
        f.write(struct.pack("<Q", len(name)) + name)
        for m in (np.eye(4), np.eye(4), np.eye(4), np.eye(4)):
            f.write(struct.pack("<16f", *m.flatten()))
        f.write(struct.pack("<ii", 2, 1))
        f.write(struct.pack("<IIII", w, h, w, h))
        f.write(struct.pack("<f", 1000.0))
        f.write(struct.pack("<Q", len(frames)))
        for pose, depth in frames:
            buf = BytesIO()
            Image.new("RGB", (w, h), (10, 20, 30)).save(buf, format="JPEG")
            color = buf.getvalue()
            d = zlib.compress(depth.astype(np.uint16).tobytes())
            f.write(struct.pack("<16f", *pose.flatten()))
            f.write(struct.pack("<QQ", 0, 0))
            f.write(struct.pack("<QQ", len(color), len(d)))
            f.write(color + d)


def test_sens_export(tmp_path):
    depth = np.arange(48).reshape(6, 8) * 10
    pose = np.eye(4)
    pose[:3, 3] = [1, 2, 3]
    _write_sens(tmp_path / "s.sens", [(pose, depth), (np.eye(4), depth), (pose, depth)])
    n = export_sens(tmp_path / "s.sens", tmp_path / "out", frame_skip=2)
    assert n == 2
    scene = FrameScene(tmp_path / "out")
    assert scene.frame_ids == [0, 2]
    f = scene.load(2)
    assert np.allclose(f.depth, depth / 1000.0)
    assert np.allclose(f.pose[:3, 3], [1, 2, 3])
