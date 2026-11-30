import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

from aurora3d.labels import SCANNET20, SCANNET20_COLORS


def write_ply(path, vertices, colors, triangles):
    v = np.empty(len(vertices), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                                       ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    v["x"], v["y"], v["z"] = vertices.T.astype(np.float32)
    v["red"], v["green"], v["blue"] = colors.T
    f = np.empty(len(triangles), dtype=[("vertex_indices", "i4", (3,))])
    f["vertex_indices"] = triangles
    PlyData([PlyElement.describe(v, "vertex"), PlyElement.describe(f, "face")]).write(str(path))


def export_for_viewer(out_dir, vertices, colors, triangles, semantic, instance, instances, metrics=None, name="", up=(0, 0, 1),
                      texture=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_ply(out / "mesh.ply", vertices, colors, triangles)
    semantic.astype(np.uint8).tofile(out / "semantic.bin")
    instance.astype(np.int32).tofile(out / "instance.bin")
    meta = {
        "name": name,
        "n_vertices": int(len(vertices)),
        "up": [round(float(v), 4) for v in up],
        "classes": [{"id": i, "name": n, "color": SCANNET20_COLORS[i].tolist()} for i, n in enumerate(SCANNET20)],
        "instances": instances,
        "metrics": metrics or {},
    }
    if texture:
        meta["texture"] = texture
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return out
