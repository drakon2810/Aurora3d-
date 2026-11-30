import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aurora3d.synthetic import make_scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_room")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--no-seg", action="store_true", help="skip simulated segmentation (run Mask2Former instead)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = make_scene(args.out, args.frames, simulate_seg=not args.no_seg, seed=args.seed)
    print(f"scene written to {out}")


if __name__ == "__main__":
    main()
