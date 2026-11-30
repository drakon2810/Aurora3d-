import json
import struct

import numpy as np
import open3d as o3d

from aurora3d.texture import unwrap, write_glb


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
