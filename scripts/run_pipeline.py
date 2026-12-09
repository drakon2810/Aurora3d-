import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aurora3d.pipeline import load_config, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="scene folder (color/ depth/ pose/ intrinsic/ seg/)")
    ap.add_argument("--out", help="output folder, default output/<scene name>")
    ap.add_argument("--config")
    ap.add_argument("--weighting", choices=["uniform", "weighted"])
    ap.add_argument("--mesh", help="use an existing mesh instead of TSDF")
    ap.add_argument("--frame-step", type=int, help="use every n-th frame for label projection")
    ap.add_argument("--voxel", type=float, help="TSDF voxel size in m (default 0.02)")
    ap.add_argument("--no-texture", action="store_true", help="skip the texture atlas")
    ap.add_argument("--depth", help="depth folder inside the scene (default depth, depth_refined after refine_depth.py)")
    args = ap.parse_args()

    cfg = load_config(args.config, **{"projection.weighting": args.weighting, "reconstruction.mesh": args.mesh,
                                         "projection.frame_step": args.frame_step, "reconstruction.depth": args.depth})
    if args.voxel:
        rc, inst = cfg["reconstruction"], cfg["instances"]
        scale = rc["voxel_size"] / args.voxel
        rc["sdf_trunc"] /= scale
        rc["voxel_size"] = args.voxel
        # a finer mesh has more vertices per square metre
        rc["min_triangles"] = round(rc["min_triangles"] * scale ** 2)
        inst["min_cell_vertices"] = round(inst["min_cell_vertices"] * scale ** 2)
        inst["min_vertices"] = round(inst["min_vertices"] * scale ** 2)
    if args.no_texture:
        cfg["texture"]["enabled"] = False
    out = args.out or Path("output") / Path(args.scene).name
    run(args.scene, out, cfg)


if __name__ == "__main__":
    main()
