import json
import struct
import zlib
from io import BytesIO

import numpy as np
from PIL import Image

from aurora3d.io.frames import Frame, FrameScene
from aurora3d.io.scannet import export_sens
from aurora3d.labels import ADE150, IGNORE, SCANNET20, object_classes, scannet20_lut
from aurora3d.projection import VoteConfig, project_labels, visible_vertices
from aurora3d.segmentation import probs_to_label

K = np.array([[100.0, 0, 31.5], [0, 100.0, 23.5], [0, 0, 1]])


def test_scannet_lut():
    lut = scannet20_lut(ADE150)
    assert lut[ADE150.index("wall")] == SCANNET20.index("wall")
    assert lut[ADE150.index("sky")] == IGNORE
    assert lut[ADE150.index("cushion")] == IGNORE
    assert lut[ADE150.index("window")] == SCANNET20.index("window")
    assert lut[ADE150.index("chest of drawers")] == SCANNET20.index("cabinet")
    assert lut[ADE150.index("swivel chair")] == SCANNET20.index("chair")
    assert lut[ADE150.index("rug")] == SCANNET20.index("floor")
    assert (scannet20_lut(SCANNET20)[:20] == np.arange(20)).all()


def test_object_classes():
    obj = object_classes(ADE150)
    for name in ("chair", "cushion", "lamp", "blind", "painting"):
        assert obj[ADE150.index(name)], name
    for name in ("wall", "floor", "ceiling", "rug", "sky"):
        assert not obj[ADE150.index(name)], name
    assert not obj[IGNORE]


def test_probs_to_label():
    probs = np.zeros((4, 1, 2), np.float32)
    probs[:, 0, 0] = [0.3, 0.3, 0.4, 0.0]
    probs[:, 0, 1] = [0.0, 0.0, 0.1, 0.9]
    label, conf = probs_to_label(probs)
    assert label.tolist() == [[2, 3]] and np.allclose(conf, [[0.4, 0.9]])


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


def test_projection_many_classes(tmp_path):
    root = tmp_path / "scene"
    for d in ("color", "depth", "pose", "intrinsic", "seg"):
        (root / d).mkdir(parents=True)
    w, h = 160, 120
    K4 = np.eye(4)
    K4[:3, :3] = [[100.0, 0, w / 2], [0, 100.0, h / 2], [0, 0, 1]]
    np.savetxt(root / "intrinsic" / "intrinsic_depth.txt", K4)
    (root / "seg" / "classes.txt").write_text("\n".join(ADE150) + "\n")
    seg = np.tile((np.arange(w) // 4).astype(np.uint8) + 100, (h, 1))  # 40 stripes, classes 100..139
    for i in range(2):
        Image.fromarray(np.zeros((h, w, 3), np.uint8)).save(root / "color" / f"{i}.jpg")
        Image.fromarray(np.full((h, w), 2000, np.uint16)).save(root / "depth" / f"{i}.png")
        Image.fromarray(seg).save(root / "seg" / f"{i}.png")
        np.savetxt(root / "pose" / f"{i}.txt", np.eye(4))
    scene = FrameScene(root)
    assert scene.classes == ADE150

    x = (np.arange(w) - w / 2) / 100.0 * 2.0
    verts = np.stack([x, np.zeros(w), np.full(w, 2.0)], 1)
    normals = np.tile([0, 0, -1.0], (w, 1))
    labels, votes, classes, n_obs = project_labels(scene, verts, normals, VoteConfig(frame_step=1))
    assert classes.tolist() == list(range(100, 140))
    assert votes.shape == (w, 40)
    assert (labels == seg[0]).all() and (n_obs == 2).all()
