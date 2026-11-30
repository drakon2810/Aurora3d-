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
    args = ap.parse_args()

    cfg = load_config(args.config, **{"projection.weighting": args.weighting, "reconstruction.mesh": args.mesh,
                                         "projection.frame_step": args.frame_step})
    out = args.out or Path("output") / Path(args.scene).name
    run(args.scene, out, cfg)


if __name__ == "__main__":
    main()
