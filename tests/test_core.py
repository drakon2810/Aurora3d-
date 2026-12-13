import numpy as np
from PIL import Image

from aurora3d.io.frames import Frame, FrameScene
from aurora3d.labels import ADE150, IGNORE, ROOM20, object_classes, room20_lut
from aurora3d.projection import VoteConfig, project_labels, visible_vertices
from aurora3d.segmentation import probs_to_label

K = np.array([[100.0, 0, 31.5], [0, 100.0, 23.5], [0, 0, 1]])


def test_room20_lut():
    lut = room20_lut(ADE150)
    assert lut[ADE150.index("wall")] == ROOM20.index("wall")
    assert lut[ADE150.index("sky")] == IGNORE
    assert lut[ADE150.index("cushion")] == IGNORE
    assert lut[ADE150.index("window")] == ROOM20.index("window")
    assert lut[ADE150.index("chest of drawers")] == ROOM20.index("cabinet")
    assert lut[ADE150.index("swivel chair")] == ROOM20.index("chair")
    assert lut[ADE150.index("rug")] == ROOM20.index("floor")
    assert (room20_lut(ROOM20)[:20] == np.arange(20)).all()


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


def test_projection_many_classes(tmp_path):
    root = tmp_path / "scene"
    for d in ("color", "depth", "pose", "intrinsic", "seg"):
        (root / d).mkdir(parents=True)
    w, h = 160, 120
    K4 = np.eye(4)
    K4[:3, :3] = [[100.0, 0, w / 2], [0, 100.0, h / 2], [0, 0, 1]]
    np.savetxt(root / "intrinsic" / "intrinsic_depth.txt", K4)
    (root / "seg" / "classes.txt").write_text("\n".join(ADE150) + "\n")
    seg = np.tile((np.arange(w) // 4).astype(np.uint8) + 100, (h, 1))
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
