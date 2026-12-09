import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aurora3d.inpaint import Lama, floor_patches, get_model, nearest_fill
from aurora3d.texture import read_glb


def main():
    ap = argparse.ArgumentParser(description="paint the floor under the furniture with LaMa")
    ap.add_argument("--out", required=True, help="result folder, e.g. output/replica_room0")
    ap.add_argument("--margin", type=float, default=0.4, help="floor around the object to paint from, m")
    ap.add_argument("--no-lama", action="store_true", help="fill with the nearest floor colour instead")
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out)
    meta = json.loads((out / "meta.json").read_text())
    ply = PlyData.read(str(out / "mesh.ply"))
    v = ply["vertex"]
    vertices = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64)
    colors = np.column_stack([v["red"], v["green"], v["blue"]])
    triangles = np.vstack(ply["face"]["vertex_indices"]).astype(np.int64)
    semantic = np.fromfile(out / "semantic.bin", np.uint8)
    instance = np.fromfile(out / "instance.bin", np.int32)
    classes = [c["name"] for c in meta["classes"]]
    corner_uv, atlas = read_glb(out / meta["texture"]) if meta.get("texture") else (None, None)

    paint = nearest_fill if args.no_lama else Lama(get_model(ROOT / "data" / "downloads" / "lama"))
    patches = floor_patches(vertices, triangles, colors, semantic, instance, meta["instances"], classes,
                            meta["up"], corner_uv, atlas, paint, margin=args.margin, progress=tqdm)

    folder = out / "inpaint"
    folder.mkdir(exist_ok=True)
    for f in folder.glob("floor_*"):
        f.unlink()
    meta["floor_patches"] = []
    for inst_id, rgba, shown, corners in patches:
        Image.fromarray(rgba).save(folder / f"floor_{inst_id}.png")
        Image.fromarray(shown).save(folder / f"floor_{inst_id}_input.jpg", quality=90)
        meta["floor_patches"].append({"id": inst_id, "image": f"inpaint/floor_{inst_id}.png",
                                      "corners": np.round(corners, 4).tolist()})
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"floor patches: {len(patches)} of {len(meta['instances'])} objects stand on the floor, "
          f"{time.time() - t0:.0f}s -> {folder}")


if __name__ == "__main__":
    main()
