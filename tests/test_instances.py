import numpy as np
from PIL import Image

from aurora3d.instances import cluster_instances, contract
from aurora3d.io.frames import FrameScene
from aurora3d.labels import SCANNET20
from aurora3d.projection import VoteConfig

TABLE = SCANNET20.index("table")


def test_contract_keeps_groups_apart():
    # two cliques, weak positive bridge and strong negative evidence between them
    a, b, w = [], [], []
    for group in (range(0, 4), range(4, 8)):
        for i in group:
            for j in group:
                if i < j:
                    a.append(i), b.append(j), w.append(5.0)
    a += [3, 0, 1, 2]
    b += [4, 5, 6, 7]
    w += [1.0, -6.0, -6.0, -6.0]
    g = contract(8, np.array(a), np.array(b), np.array(w))
    assert len(set(g[:4])) == 1 and len(set(g[4:])) == 1
    assert g[0] != g[4]


def _plane(x0, x1, step=0.02):
    x, y = np.meshgrid(np.arange(x0, x1, step), np.arange(0, 1, step))
    return np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1)


def test_gap_merge():
    labels = lambda v: np.full(len(v), TABLE, np.uint8)
    close = np.concatenate([_plane(0, 1), _plane(1.12, 2)])
    far = np.concatenate([_plane(0, 1), _plane(1.5, 2.5)])
    inst, _ = cluster_instances(close, labels(close), merge_gap=0.2, min_vertices=100)
    assert len(set(inst)) == 1
    inst, _ = cluster_instances(far, labels(far), merge_gap=0.2, min_vertices=100)
    assert len(set(inst)) == 2


def _top_down_scene(root, n_frames=4, w=320, h=240, f=200.0):
    for d in ("color", "depth", "pose", "intrinsic", "seg", "inst"):
        (root / d).mkdir(parents=True)
    K = np.eye(4)
    K[0, 0] = K[1, 1] = f
    K[0, 2], K[1, 2] = w / 2, h / 2
    np.savetxt(root / "intrinsic" / "intrinsic_depth.txt", K)
    pose = np.eye(4)
    pose[:3, :3] = np.diag([1.0, -1.0, -1.0])  # looking straight down
    pose[:3, 3] = (1.0, 0.5, 2.0)
    inst = np.where(np.arange(w) < w // 2, TABLE * 256 + 1, TABLE * 256 + 2)
    for i in range(n_frames):
        Image.fromarray(np.zeros((h, w, 3), np.uint8)).save(root / "color" / f"{i}.jpg")
        Image.fromarray(np.full((h, w), 2000, np.uint16)).save(root / "depth" / f"{i}.png")
        Image.fromarray(np.full((h, w), TABLE, np.uint8)).save(root / "seg" / f"{i}.png")
        Image.fromarray(np.tile(inst, (h, 1)).astype(np.uint16)).save(root / "inst" / f"{i}.png")
        np.savetxt(root / "pose" / f"{i}.txt", pose)
    return FrameScene(root)


def test_masks_split_touching_tables(tmp_path):
    scene = _top_down_scene(tmp_path / "scene")
    v = _plane(0, 2)  # two tables pushed together, the masks split them at x = 1
    labels = np.full(len(v), TABLE, np.uint8)
    cfg = VoteConfig(frame_step=1)

    inst, n = cluster_instances(v, labels, min_vertices=100)
    assert n == 0 and len(set(inst)) == 1

    # a frame that sees no object at all is skipped
    away = np.loadtxt(scene.root / "pose" / "0.txt")
    away[0, 3] = 50.0
    np.savetxt(scene.root / "pose" / "0.txt", away)
    inst, n = cluster_instances(v, labels, min_vertices=100, scene=scene, cfg=cfg)
    assert n == 3
    assert len(set(inst)) == 2
    left, right = inst[v[:, 0] < 0.9], inst[v[:, 0] > 1.1]
    assert len(set(left)) == 1 and len(set(right)) == 1 and left[0] != right[0]
