import json
import struct

import numpy as np
import open3d as o3d

from aurora3d.inpaint import floor_patches
from aurora3d.labels import SCANNET20
from aurora3d.texture import read_glb, unwrap, write_glb


def _box():
    mesh = o3d.geometry.TriangleMesh.create_box(1.2, 0.8, 0.6).subdivide_midpoint(4)
    return np.asarray(mesh.vertices), np.asarray(mesh.triangles)


def test_unwrap_box():
    v, t = _box()
    uv = unwrap(v, t, 1024)
    assert uv.min() > 0 and uv.max() < 1
    area = np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
    e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    ratio = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / area
    assert np.allclose(ratio, ratio[0], rtol=1e-3)  # flat faces keep their proportions
    px = np.floor(uv.mean(1) * 1024).astype(int)
    assert len(np.unique(px, axis=0)) == len(t)  # no two triangles share texels


def test_glb(tmp_path):
    v, t = _box()
    uv = unwrap(v, t, 256)
    write_glb(tmp_path / "box.glb", v, t, uv, np.zeros((256, 256, 3), np.uint8))
    data = (tmp_path / "box.glb").read_bytes()
    magic, version, total = struct.unpack("<4sII", data[:12])
    assert magic == b"glTF" and version == 2 and total == len(data)
    n = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20:20 + n])
    assert gltf["accessors"][2]["count"] == 3 * len(t)
    assert gltf["accessors"][0]["count"] >= len(v)

    corner_uv, atlas = read_glb(tmp_path / "box.glb")
    assert corner_uv.shape == (len(t), 3, 2) and atlas.shape == (256, 256, 3)
    assert np.allclose(corner_uv[..., 0], uv[..., 0], atol=1e-6)
    assert np.allclose(corner_uv[..., 1], 1 - uv[..., 1], atol=1e-6)


def test_floor_patch():
    # 3 x 3 m floor with a hole under a 0.6 m box standing in the middle
    floor = o3d.geometry.TriangleMesh.create_box(3, 3, 0.001).subdivide_midpoint(5)
    fv, ft = np.asarray(floor.vertices) - [1.5, 1.5, 0.001], np.asarray(floor.triangles)
    under = (np.abs(fv[ft].mean(1)[:, :2]) < 0.35).all(1)
    ft = ft[~under]
    box = o3d.geometry.TriangleMesh.create_box(0.6, 0.6, 0.5).subdivide_midpoint(3)
    bv, bt = np.asarray(box.vertices) - [0.3, 0.3, 0], np.asarray(box.triangles)
    vertices = np.vstack([fv, bv])
    triangles = np.vstack([ft, bt + len(fv)])
    colors = np.vstack([np.tile([200, 100, 50], (len(fv), 1)), np.tile([20, 20, 20], (len(bv), 1))])
    semantic = np.r_[np.full(len(fv), SCANNET20.index("floor")), np.full(len(bv), SCANNET20.index("bed"))].astype(np.uint8)
    instance = np.r_[np.full(len(fv), -1), np.zeros(len(bv))].astype(np.int32)
    instances = [{"id": 0, "class": "bed"}]

    patches = floor_patches(vertices, triangles, colors, semantic, instance, instances, SCANNET20, (0, 0, 1))
    assert len(patches) == 1
    inst_id, rgba, shown, corners = patches[0]
    assert inst_id == 0 and rgba.shape == (512, 512, 4)
    assert (shown[256, 256] == (255, 0, 255)).all()  # the hole was marked for painting
    assert rgba[256, 256, 3] == 255 and rgba[5, 5, 3] == 0  # shown under the box only
    assert np.abs(rgba[256, 256, :3].astype(int) - [200, 100, 50]).max() < 3
    assert np.allclose(corners[:, 2], -0.004, atol=1e-3)
    assert np.allclose(np.abs(corners[:, :2]), 0.7, atol=1e-3)  # 0.6 m box + 0.4 m margin on each side
